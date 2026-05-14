
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets.SequenceDatasets import dataset
from datasets.sequence_aug import *
from tqdm import tqdm
import logging

signal_size = 1024

domain_suffixes = ["_20_0", "_30_2"]

label_mapping_bearing = {
    "health": 0,
    "ball": 1,
    "comb": 2,
    "inner": 3,
    "outer": 4,
}

label_mapping_gear = {
    "health": 0,
    "chipped": 1,
    "miss": 2,
    "root": 3,
    "surface": 4,
}

label_mapping_all = {
    "health": 0, "chipped": 1, "miss": 2, "root": 3, "surface": 4,
    "ball": 5, "comb": 6, "inner": 7, "outer": 8,
}

def get_files(root_dir, task_domains, fault_type):
    """
     fault_type 
    """
    data_paths = []
    labels = []
    
    selected_suffixes = [domain_suffixes[i] for i in task_domains]
    logging.info(f" SEU  - : {fault_type}, (): {selected_suffixes}")

    if fault_type == 'bearing':
        datasets_to_scan = ["bearingset"]
        current_label_mapping = label_mapping_bearing
    elif fault_type == 'gear':
        datasets_to_scan = ["gearset"]
        current_label_mapping = label_mapping_gear
    elif fault_type == 'all':
         datasets_to_scan = ["bearingset", "gearset"]
         current_label_mapping = label_mapping_all
    else:
        raise ValueError(f" fault_type: {fault_type} 'bearing', 'gear',  'all'")

    sorted_keys = sorted(current_label_mapping.keys(), key=len, reverse=True)

    for dataset_folder in datasets_to_scan: 
        full_path = os.path.join(root_dir, dataset_folder)
        
        if not os.path.exists(full_path):
            logging.warning(f"[SEU] : {full_path}")
            continue
            
        for filename in tqdm(os.listdir(full_path), desc=f" {dataset_folder}"):
            
            file_path = os.path.join(full_path, filename)
            fn_lower = filename.lower().strip() 
            
            if not fn_lower.endswith(".csv"):
                continue 

            domain_match = False
            for suffix in selected_suffixes:
                if (suffix + ".csv") in fn_lower: 
                    domain_match = True
                    break
            
            if not domain_match:
                continue 

            matched_key = None
            for key in sorted_keys:
                if key in fn_lower: 
                    if fault_type == 'gear' and dataset_folder == 'bearingset' and key == 'health':
                        continue
                    if fault_type == 'bearing' and dataset_folder == 'gearset' and key == 'health':
                         continue
                        
                    matched_key = key
                    break
            
            if not matched_key:
                continue 
            
            data_paths.append(file_path)
            labels.append(current_label_mapping[matched_key])
                        
    return [data_paths, labels]


def data_load(filename, label):
    data_multimodal, lab = [], []
    
    try:
        delimiter_to_use = '\t'
        if "ball_20_0.csv" in filename:
            delimiter_to_use = ','

        data_csv = pd.read_csv(filename, header=None, delimiter=delimiter_to_use, skiprows=16)
        data_csv = data_csv.values
        
        if data_csv.shape[1] < 5:
             raise ValueError(f" ({data_csv.shape[1]})")

        vibration_signal = data_csv[:, 0]
        torque_signal = data_csv[:, 4]

        min_len = min(len(vibration_signal), len(torque_signal))
        vibration_signal = vibration_signal[:min_len]
        torque_signal = torque_signal[:min_len]

        start, end = 0, signal_size
        while end <= min_len:
            vibration_slice = vibration_signal[start:end]
            torque_slice = torque_signal[start:end]
            
            vibration_slice = np.nan_to_num(vibration_slice.astype(np.float32))
            torque_slice = np.nan_to_num(torque_slice.astype(np.float32))

            multimodal_sample = np.stack((vibration_slice, torque_slice), axis=0)
            data_multimodal.append(multimodal_sample)
            lab.append(label)
            start += signal_size
            end += signal_size
            
    except Exception as e:
        logging.error(f" {filename} : {e}") 

    return data_multimodal, lab

# --------------------------------------------------------------------------------------------------------------------
class SEU(object):
    
    inputchannel = 2 

    def __init__(self, data_dir, transfer_task, normlizetype="0-1", fault_type='bearing'):
        self.data_dir = data_dir
        self.source_N = transfer_task[0]
        self.target_N = transfer_task[1]
        self.normlizetype = normlizetype
        self.fault_type = fault_type

        if fault_type == 'bearing':
            self.num_classes = len(label_mapping_bearing)
        elif fault_type == 'gear':
            self.num_classes = len(label_mapping_gear)
        elif fault_type == 'all':
             self.num_classes = len(label_mapping_all)
        else:
            raise ValueError(f" fault_type: {fault_type}")
        logging.info(f"SEU : {fault_type}, : {self.num_classes}")
        
        self.data_transforms = {
            'train': Compose([
                Normalize(self.normlizetype),
                RandomStretch(sigma=0.3), 
                Retype(),
            ]),
            'val': Compose([
                Normalize(self.normlizetype),
                Retype(),
            ])
        }

    def data_split(self, transfer_learning=True):
        if transfer_learning:
            source_files, source_labels_list = get_files(self.data_dir, self.source_N, self.fault_type)
            source_data, source_labels = [], []
            
            if not source_files:
                 logging.error(f"get_files(Source) ")
            
            for file_path, label in tqdm(zip(source_files, source_labels_list), desc=" (SEU)"):
                data, labels_loaded = data_load(file_path, label)
                if not data: continue
                source_data.extend(data)
                source_labels.extend(labels_loaded)
            
            if not source_data:
                logging.error(f": ")
                empty_ds = dataset(list_data=pd.DataFrame({"data": [], "label": []}))
                return empty_ds, empty_ds, empty_ds, empty_ds

            source_pd = pd.DataFrame({"data": source_data, "label": source_labels})
            
            train_pd, val_pd = train_test_split(source_pd, test_size=0.2, random_state=40, stratify=source_pd["label"])
            source_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            source_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            target_files, target_labels_list = get_files(self.data_dir, self.target_N, self.fault_type)
            
            if not target_files:
                 logging.error(f"get_files(Target) ")

            target_data, target_labels = [], []
            for file_path, label in tqdm(zip(target_files, target_labels_list), desc=" (SEU)"):
                data, labels_loaded = data_load(file_path, label)
                if not data: continue
                target_data.extend(data)
                target_labels.extend(labels_loaded)

            if not target_data:
                logging.error(f": ")
                empty_ds = dataset(list_data=pd.DataFrame({"data": [], "label": []}))
                return source_train, source_val, empty_ds, empty_ds

            target_pd = pd.DataFrame({"data": target_data, "label": target_labels})
            
            train_pd, val_pd = train_test_split(target_pd, test_size=0.2, random_state=40, stratify=target_pd["label"])
            target_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            target_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])
            
            return source_train, source_val, target_train, target_val
        else:
            raise NotImplementedError(" (transfer_learning=True)")