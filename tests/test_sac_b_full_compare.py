import copy
import hashlib
import json

import pytest
import yaml

from src.report.sac_b_full_compare import frozen_config,validate_pair


def pair():
    a={'arch':{'d':64},'split_fingerprint':'same',
       'train':{'reward':{'discover':1.,'relisten':2.},'gamma':.5,'double_q':'swap','n_train_users':10000,
                'n_val_users':5000,'train_users_md5':'same','batch_size':512,'max_epochs':20,'patience':6,
                'lr':.001,'seed':42,'optimizer':'adam'}}
    b=copy.deepcopy(a);b['train'].update(warmup_updates=384,q_weight_mode='raw')
    b.update(status='early_stop',checkpoint_training_state={'weighted_updates':100})
    return a,b


def test_completed_pair_keeps_shared_protocol_and_accepts_early_stop():
    a,b=pair();validate_pair(a,b)


@pytest.mark.parametrize('key,value',[('reward',{'discover':.2,'relisten':1.}),('gamma',0.),
                                     ('train_users_md5','other'),('warmup_updates',1000)])
def test_comparison_rejects_mixed_reward_cohort_or_unauthorized_warmup(key,value):
    a,b=pair();b['train'][key]=value
    with pytest.raises(ValueError):validate_pair(a,b)


def test_source_config_matches_the_training_fingerprint():
    from src.data.config import ROOT
    content=(ROOT/'config/data.yaml').read_bytes()
    cfg=frozen_config({'provenance':{'source_sha256':{'config/data.yaml':hashlib.sha256(content).hexdigest()}}})
    assert cfg==yaml.safe_load(content)
