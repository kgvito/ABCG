import numpy as np
import os

interpolation_method = 'supersmoother'  # or 'linear' etc.
missing_rate = 0.0
noise_level = 0.0

root = os.getcwd()
npz_path = os.path.join(
    root, "pyists", "classification", "abcg", "data", "physionet2012",
    str(interpolation_method), str(missing_rate), str(noise_level), "physionet2012_dataset.npz"
)

# read npz file, get number of samples
if not os.path.exists(npz_path):
    raise FileNotFoundError(f"npz file not found: {npz_path}")
data = np.load(npz_path, allow_pickle=True)
n_samples = data['X'].shape[0]

# traverse original data directory, collect ts_id
raw_data_path = os.path.join(root, "pyists", "data", "dataset", "container", "physionet_2012")
all_ids = []
for set_name in ['a', 'b', 'c']:
    set_dir = os.path.join(raw_data_path, f"set-{set_name}")
    if not os.path.exists(set_dir):
        continue
    for fname in os.listdir(set_dir):
        if fname.endswith('.txt') or fname.endswith('.csv'):
            ts_id = fname.split('.')[0]
            all_ids.append(ts_id)

# sort, consistent with npz file generation
unique_ts_ids = sorted(all_ids)
# truncate to consistent with npz file sample count
unique_ts_ids = unique_ts_ids[:n_samples]

# save ts_id_order.npy
ts_id_order_path = os.path.join(root, "pyists", "classification", "abcg", "data", "physionet2012", "ts_id_order.npy")
np.save(ts_id_order_path, np.array(unique_ts_ids))
print(f"ts_id_order.npy saved to: {ts_id_order_path}") 