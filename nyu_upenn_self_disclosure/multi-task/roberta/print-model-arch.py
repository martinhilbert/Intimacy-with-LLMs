import sys
sys.path.append("/Users/sruthysabesan/aisc_rd/nyu_upenn_self_disclosure/")  # Adjust path as needed
import models  # Now it should work

import torch
model1 = torch.load("full_model.p", map_location="cpu")
print(model1)

model2 = torch.load("self-disclosure_multitask_RoBERTa_bestperforming.p", map_location="cpu")
print(model2)
