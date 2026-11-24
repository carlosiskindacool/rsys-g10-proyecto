import json
from src.models.sqn import SQNRecommender

def test_checkpoint_restores_reference_reward_and_td_parameters(tmp_path):
    config={'arch':{'window':5,'d':8,'heads':2,'layers':1,'dropout':0},
            'train':{'gamma':0.3,'reward':{'discover':0.2,'relisten':1.0},'double_q':'swap','next_topk':7,'target_every':31}}
    (tmp_path/'config.json').write_text(json.dumps(config))
    m=SQNRecommender.from_run(tmp_path,device='cpu')
    assert m.reward==config['train']['reward'] and m.gamma==0.3 and m.next_topk==7 and m.target_every==31
    override=SQNRecommender.from_run(tmp_path,gamma=0)
    assert override.gamma==0
