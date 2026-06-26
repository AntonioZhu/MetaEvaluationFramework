# import pickle
# with open('/net/inltitan1.epfl.ch/scratch2/Xiaoyong/Artifact_cancellation/FND/SWEC_ETHZ_data/pat123_ALLclips_4s.pkl', 'rb') as f:
#     data = pickle.load(f)
# print(data.keys())  # or data['01'].keys()
# print(len(data['01']['seizure_clips']), len(data['01']['non_seizure_clips']))

import numpy as np
load = np.load('/net/inltitan1.epfl.ch/scratch2/Xiaoyong/Artifact_cancellation/FND/SWEC_ETHZ_data/pat123_ALLclips_4s_non_seizure_data.npy')
print(load.shape)