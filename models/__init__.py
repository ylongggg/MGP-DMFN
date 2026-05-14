#!/usr/bin/python
# -*- coding:utf-8 -*-

from models.MGA_DMFN_combines import MGA_DMFN

#  (A-2  A-10)
from AblationExperiment.CGA_DMFN import CGA_DMFN           # A-2:  (DSBN)
from AblationExperiment.FGA_DMFN import FGA_DMFN           # A-3: 
from AblationExperiment.MGA_DSFN import MGA_DSFN           # A-4: 
from AblationExperiment.MGA_SMFN import MGA_SMFN           # A-5: 
from AblationExperiment.MGA_DMFN_MMD import MGA_DMFN_MMD   # A-6: MMD
from AblationExperiment.MGA_DMFN_BN import MGA_DMFN_BN     # A-7: BN
from AblationExperiment.SimpleConcatNet import SimpleConcatNet  # A-8:  (BN)
from AblationExperiment.SimpleConcatNet_DSBN import SimpleConcatNet_DSBN  # A-9:  (DSBN)
from AblationExperiment.CGA_DMFN_BN import CGA_DMFN_BN     # A-10:  (BN)

from models.FineGrainedStream import FocusedFineGrainedStream
from models.AdversarialNet import AdversarialNet
# DAGCN_featurestorch_geometric
from models.DAGCN import DAGCN_features
from ContrastExperiment.CNN_1D import CNN_1D
from ContrastExperiment.CNN_1D_SINGLE import CNN_1D_SINGLE
from ContrastExperiment.CORAL import CORAL
from ContrastExperiment.DANN import DANN
# 
from ContrastExperiment.CORAL_1D import CORAL_1D
from ContrastExperiment.DANN_1D import DANN_1D
from AblationExperiment.SWD_1D import SWD_1D
from ContrastExperiment.MMFNet import MMFNet
from ContrastExperiment.DS_HDA_Net import DS_HDA_Net
# MCMI_GCFN,torch_geometric
from ContrastExperiment.MCMI_GCFN import MCMI_GCFN
from ContrastExperiment.TCDD import TCDD
from ContrastExperiment.AICDA import AICDA
from ContrastExperiment.MDCFN import MDCFN
from models.MGA_DMFN_Advanced import MGA_DMFN_Advanced


# 
def get_DAGCN_features():
    """DAGCN_features,torch_geometric"""
    from models.DAGCN import DAGCN_features
    return DAGCN_features

def get_MCMI_GCFN():
    """MCMI_GCFN,torch_geometric"""
    from ContrastExperiment.MCMI_GCFN import MCMI_GCFN
    return MCMI_GCFN