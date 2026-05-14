

import logging, os, time, warnings, numpy as np, math, torch
from torch import nn, optim
from utils.lr_scheduler import transferLearning
import models, datasets
from tqdm import tqdm
from utils.save import Save_Tool
from sklearn.metrics import f1_score, recall_score
from utils.visualize import plot_confusion_matrix, plot_tsne
from utils.losses import coral_loss
from utils.losses import DAN
from utils.losses import SWD_loss

class train_utils(object):
    def __init__(self, args, save_dir):
        self.args = args
        self.save_dir = save_dir
        self.num_classes = 0

    def setup(self):
        args = self.args
        if torch.cuda.is_available():
            self.device, self.device_count = torch.device("cuda"), torch.cuda.device_count()
            torch.backends.cudnn.benchmark = True
        else:
            self.device, self.device_count = torch.device("cpu"), 1
        
        Dataset = getattr(datasets, args.data_name)
        dataset_manager = Dataset(data_dir=args.data_dir, transfer_task=args.transfer_task, normlizetype=args.normlizetype)
        self.datasets = {}
        self.datasets['source_train'], self.datasets['source_val'], self.datasets['target_train'], self.datasets['target_val'] = dataset_manager.data_split(transfer_learning=True)
        self.dataloaders = {x: torch.utils.data.DataLoader(self.datasets[x], batch_size=args.batch_size, shuffle=(x.endswith('train')), num_workers=args.num_workers, pin_memory=(self.device.type == 'cuda'), drop_last=(x.endswith('train'))) for x in ['source_train', 'source_val', 'target_train', 'target_val']}
        
        self.num_classes = dataset_manager.num_classes
        ModelClass = getattr(models, args.model_name)
        self.model = ModelClass(cnn_output_channels=args.cnn_output_channels, num_heads=args.num_heads, num_segments=args.num_segments)
        self.classifier_layer = nn.Linear(self.model.output_num(), self.num_classes)

        
        if 'MMD' in args.model_name:
            logging.info("Domain adaptation method: MMD (Multi-Kernel Maximum Mean Discrepancy)")
        else:
            logging.info("Domain adaptation method: SWD (Sliced Wasserstein Distance)")
         
        
        # self.max_iter = len(self.dataloaders['target_train']) * (args.max_epoch - args.middle_epoch)
        # in_feature_adv = self.model.output_num()
        # self.D_final = getattr(models, 'AdversarialNet')(in_feature=in_feature_adv, hidden_size=args.hidden_size, max_iter=self.max_iter)
        
        # discriminator_lr = args.lr * 0.1
        
        parameter_list = [
            {"params": self.model.parameters(), "lr": args.lr},
            {"params": self.classifier_layer.parameters(), "lr": args.lr},
            # {"params": self.D_final.parameters(), "lr": discriminator_lr}
        ]
        
        self.optimizer = optim.Adam(parameter_list, weight_decay=args.weight_decay)
        
        if args.lr_scheduler == 'Cosine':
           self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=args.max_epoch, eta_min=1e-7)
        else:
           self.lr_scheduler = None
           
        self.model.to(self.device)
        self.classifier_layer.to(self.device)
        

        self.criterion = nn.CrossEntropyLoss()
        
        self.start_epoch = 0
        logging.info("Setup complete. Model is ready for training.")

    def train(self):
        args = self.args
        best_acc = 0.0
        save_list = Save_Tool(max_num=args.max_model_num)

        for epoch in range(self.start_epoch, args.max_epoch):
            logging.info(f"\n{'='*60}")
            logging.info(f"Epoch {epoch + 1}/{args.max_epoch}")
            logging.info(f"{'='*60}")
            
            if 'target_train' in self.dataloaders:
                iter_target = iter(self.dataloaders['target_train'])
            
            for phase in ['source_train', 'source_val', 'target_val']:
                epoch_start = time.time()
                epoch_loss, epoch_acc, epoch_length = 0, 0.0, 0
                is_train = phase == 'source_train'
                
                self.model.train(is_train)
                self.classifier_layer.train(is_train)
                
                # if hasattr(self, 'D_final'):
                #     self.D_final.train(is_train)

                for i, (inputs, labels) in enumerate(tqdm(self.dataloaders[phase], desc=f"Epoch {epoch} - {phase}")):
                    
                    use_adaptation = is_train and epoch >= args.middle_epoch
                    batch_size = inputs.size(0)

                    
                    
                    if use_adaptation:
                        
                        target_inputs, _ = next(iter_target, (None, None))
                        if target_inputs is None:
                            iter_target = iter(self.dataloaders['target_train'])
                            target_inputs, _ = next(iter_target)
                        
                        inputs = torch.cat((inputs, target_inputs), dim=0)
                        source_domain_labels = torch.zeros(batch_size, dtype=torch.long, device=self.device)
                        target_domain_labels = torch.ones(target_inputs.size(0), dtype=torch.long, device=self.device)
                        domain_label_tensor = torch.cat((source_domain_labels, target_domain_labels), dim=0)
                    
                    elif phase == 'target_val':
                        
                        if epoch >= args.middle_epoch:
                            
                            domain_label_tensor = torch.ones(batch_size, dtype=torch.long, device=self.device)
                        else:
                            
                            domain_label_tensor = torch.zeros(batch_size, dtype=torch.long, device=self.device)
                    
                    else: 
                        
                        domain_label_tensor = torch.zeros(batch_size, dtype=torch.long, device=self.device)
                    
                    
                    inputs, labels = inputs.to(self.device), labels.to(self.device)

                    with torch.set_grad_enabled(is_train):
                        feature_dict = self.model(inputs, domain_label_tensor)
                        final_features = feature_dict['final']
                        outputs = self.classifier_layer(final_features)
                        
                        logits = outputs if not use_adaptation else outputs.narrow(0, 0, batch_size)
                        loss = self.criterion(logits, labels)
                        
                        
                        if use_adaptation:
                            
                            source_final_features = final_features.narrow(0, 0, batch_size)
                            target_final_features = final_features.narrow(0, batch_size, target_inputs.size(0))

                            
                            if 'MMD' in args.model_name:
                                
                                adaptation_loss = DAN(source_final_features, target_final_features)
                                
                                if epoch == args.middle_epoch and i == 0:
                                    logging.info(f"[Epoch {epoch}]  MMD ")
                            else:
                                
                                adaptation_loss = SWD_loss(source_final_features, target_final_features)
                            
                            total_adaptation_loss = args.w_adapt * adaptation_loss
                            
                            
                            ramp_up_epochs = 20
                            start_ramp_epoch = args.middle_epoch
                            current_ramp_epoch = epoch - start_ramp_epoch
                            if current_ramp_epoch < ramp_up_epochs:
                                ramp_weight = current_ramp_epoch / ramp_up_epochs
                                lam_dann = ramp_weight
                            else:
                                lam_dann = 1.0
                            
                            loss += lam_dann * total_adaptation_loss
                        
                        pred = logits.argmax(dim=1)
                        if phase == 'target_val' and i == 0: 
                            print(f"\n--- Target Val Sanity Check (Epoch {epoch}) ---")
                            print(f"Sample Predictions: {pred.cpu().numpy()[:20]}")
                            print(f"Sample True Labels: {labels.cpu().numpy()[:20]}")
                            print(f"--- End Check ---\n")
                        correct = torch.eq(pred, labels).float().sum().item()
                        loss_temp = loss.item() * labels.size(0)
                        epoch_loss += loss_temp
                        epoch_acc += correct
                        epoch_length += labels.size(0)
                        
                        if is_train:
                            self.optimizer.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                            self.optimizer.step()
                
                epoch_loss /= epoch_length
                epoch_acc /= epoch_length
                
                
                if phase == 'source_train':
                    logging.info(f'Train - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc*100:.2f}%')
                elif phase == 'source_val':
                    logging.info(f'Source Val - Loss: {epoch_loss:.4f}, Acc: {epoch_acc*100:.2f}%, '
                                f'F1: 0.0000, Recall: 0.0000')
                elif phase == 'target_val':
                    logging.info(f'Target Val - Loss: {epoch_loss:.4f}, Acc: {epoch_acc*100:.2f}%, '
                                f'F1: 0.0000, Recall: 0.0000')

                if phase == 'target_val':
                    if epoch_acc > best_acc:
                        best_acc = epoch_acc
                        logging.info(f"✅ New best model saved! Target Acc: {epoch_acc*100:.2f}%")
                        model_to_save = {'model': self.model.state_dict(), 'classifier': self.classifier_layer.state_dict()}
                        torch.save(model_to_save, os.path.join(self.save_dir, 'best_model.pth'))
            
            
            if self.lr_scheduler:
                self.lr_scheduler.step(epoch)
            current_lr = self.optimizer.param_groups[0]['lr']
            logging.info(f"Learning rate: {current_lr:.6f}")
        
        
        self.final_visualization()
        return best_acc  

    def final_visualization(self):
        logging.info("Training complete. Starting final visualization...")
        best_model_path = os.path.join(self.save_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path)
            self.model.load_state_dict(checkpoint['model'])
            self.classifier_layer.load_state_dict(checkpoint['classifier'])
        else:
            logging.warning("Best model not found. Using the model from the last epoch.")

        self.model.eval()
        self.classifier_layer.eval()

        all_features, all_labels, all_preds = [], [], []
        with torch.no_grad():
            for inputs, labels in tqdm(self.dataloaders['target_val'], desc="Extracting target features for visualization"):
                inputs = inputs.to(self.device)
                domain_label_tensor = torch.ones(inputs.size(0), dtype=torch.long, device=self.device) # Target domain is 1
                feature_dict = self.model(inputs, domain_label_tensor)
                final_features = feature_dict['final']
                outputs = self.classifier_layer(final_features)
                preds = torch.argmax(outputs, 1)
                all_features.append(final_features.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
        
        features_np = np.concatenate(all_features)
        labels_np = np.concatenate(all_labels)
        preds_np = np.concatenate(all_preds)                         

        class_names = [str(i) for i in range(self.num_classes)]
        source_condition = f"C{self.args.transfer_task[0][0] + 1}"
        target_condition = f"C{self.args.transfer_task[1][0] + 1}"
        plot_title = f"{self.args.model_name} ({source_condition} -> {target_condition})"

        logging.info("Generating t-SNE plot...")
        plot_tsne(features=features_np, labels=labels_np, class_names=class_names, save_dir=self.save_dir, title=plot_title)

        logging.info("Generating confusion matrix...")
        plot_confusion_matrix(y_true=labels_np, y_pred=preds_np, class_names=class_names, save_dir=self.save_dir, title=plot_title)
        
        logging.info("All visualization charts have been generated.")