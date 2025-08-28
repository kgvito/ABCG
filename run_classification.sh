
# abcg
pyists exp -m abcg -t classification --default --run --dataset physionet_2012 --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m abcg -t classification --default --run --dataset asas --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m abcg -t classification --default --run --dataset linear --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m abcg -t classification --default --run --dataset macho --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m abcg -t classification --default --run --dataset ucr_uea_Strawberry --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m abcg -t classification --default --run --dataset ucr_uea_Yoga --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# alnn_gru
pyists exp -m alnn_gru -t classification --default --run --dataset physionet_2012 --use_time --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset asas --use_time --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset linear --use_time --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset macho --use_time --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset ucr_uea_FaceAll --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset ucr_uea_ECG5000 --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset ucr_uea_Strawberry --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m alnn_gru -t classification --default --run --dataset ucr_uea_Yoga --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# arctime_sde
pyists exp -m arctime_sde -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m arctime_sde -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m arctime_sde -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m arctime_sde -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m arctime_sde -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y


# ctrl
pyists exp -m ctrl -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m ctrl -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m ctrl -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m ctrl -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m ctrl -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ctrl -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ctrl -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# dual_dynamics
pyists exp -m dual_dynamics -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m dual_dynamics -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m dual_dynamics -t classification --default --run --dataset asas --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m dual_dynamics -t classification --default --run --dataset linear --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m dual_dynamics -t classification --default --run --dataset macho --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m dual_dynamics -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m dual_dynamics -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m dual_dynamics -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# diffode
pyists exp -m diffode -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m diffode -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m diffode -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m diffode -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m diffode -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m diffode -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m diffode -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m diffode -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m diffode -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# gru 
pyists exp -m gru -t classification --default --run --dataset physionet_2012 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m gru -t classification --default --run --dataset physionet_2019 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m gru -t classification --default --run --dataset asas --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t classification --default --run --dataset linear --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t classification --default --run --dataset macho --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t classification --default --run --dataset ucr_uea_FaceAll --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t classification --default --run --dataset ucr_uea_ECG5000 --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t classification --default --run --dataset ucr_uea_Strawberry --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t classification --default --run --dataset ucr_uea_Yoga --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t forecasting --default --run --dataset asas --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru -t imputation --default --run --dataset asas --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# gru_delta_t
pyists exp -m gru_delta_t -t classification --default --run --dataset physionet_2012 --use_time --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset physionet_2019 --use_time --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset asas --use_time --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset linear --use_time --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset macho --use_time --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset ucr_uea_FaceAll --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset ucr_uea_ECG5000 --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset ucr_uea_Strawberry --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m gru_delta_t -t classification --default --run --dataset ucr_uea_Yoga --use_time --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y``

# grud
pyists exp -m grud -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m grud -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m grud -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m grud -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m grud -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m grud -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m grud -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m grud -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m grud -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# hcmonet
pyists exp -m hcmonet -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m hcmonet -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m hcmonet -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m hcmonet -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m hcmonet -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m hcmonet -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m hcmonet -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m hcmonet -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m hcmonet -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y``

# ipnet
pyists exp -m ipnet -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m ipnet -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m ipnet -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ipnet -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ipnet -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ipnet -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ipnet -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ipnet -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ipnet -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# ivpvae
pyists exp -m ivp_vae -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m ivp_vae -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m ivp_vae -t classification --default --run --dataset asas --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ivp_vae -t classification --default --run --dataset linear --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ivp_vae -t classification --default --run --dataset macho --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ivp_vae -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ivp_vae -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m ivp_vae -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# kap_cde
pyists exp -m kap_cde -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m kap_cde -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m kap_cde -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m kap_cde -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m kap_cde -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m kap_cde -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m kap_cde -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m kap_cde -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m kap_cde -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y


# latentcde
pyists exp -m latentcde -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m latentcde -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m latentcde -t classification --default --run --dataset asas --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentcde -t classification --default --run --dataset linear --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentcde -t classification --default --run --dataset macho --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentcde -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentcde -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentcde -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N

# latentode
pyists exp -m latentode -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m latentode -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m latentode -t classification --default --run --dataset asas --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentode -t classification --default --run --dataset linear --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentode -t classification --default --run --dataset macho --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentode -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentode -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentode -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N
pyists exp -m latentode -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # N

# latentsde
pyists exp -m latentsde -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m latentsde -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # N
pyists exp -m latentsde -t classification --default --run --dataset asas --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentsde -t classification --default --run --dataset linear --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentsde -t classification --default --run --dataset macho --uniform_sampling --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentsde -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentsde -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentsde -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m latentsde -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# lstm 
pyists exp -m lstm -t classification --default --run --dataset physionet_2012 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m lstm -t classification --default --run --dataset physionet_2019 --batch_first --bias  --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m lstm -t classification --default --run --dataset asas --batch_first --bias  --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m lstm -t classification --default --run --dataset linear --batch_first --bias  --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m lstm -t classification --default --run --dataset macho --batch_first --bias  --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m lstm -t classification --default --run --dataset ucr_uea_FaceAll --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m lstm -t classification --default --run --dataset ucr_uea_ECG5000 --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m lstm -t classification --default --run --dataset ucr_uea_Strawberry --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m lstm -t classification --default --run --dataset ucr_uea_Yoga --batch_first --bias --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# mamba
pyists exp -m mamba -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mamba -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mamba -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mamba -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mamba -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# miam
pyists exp -m miam -t classification --default --run --dataset physionet_2012 --use_optuna --ontptuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m miam -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m miam -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m miam -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m miam -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m miam -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m miam -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m miam -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m miam -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# mrnn
pyists exp -m mrnn -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mrnn -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mrnn -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mrnn -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mrnn -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy # Y
pyists exp -m mrnn -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy # Y
pyists exp -m mrnn -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy # Y
pyists exp -m mrnn -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy # Y
pyists exp -m mrnn -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy # Y

# mtgnn
pyists exp -m mtgnn -t classification --default --run --dataset physionet_2012 --gcn_true --buildA_true  # N
pyists exp -m mtgnn -t classification --default --run --dataset physionet_2019 --gcn_true --buildA_true  # N
pyists exp -m mtgnn -t classification --default --run --dataset asas --gcn_true --buildA_true  # Y
pyists exp -m mtgnn -t classification --default --run --dataset linear --gcn_true --buildA_true  # Y
pyists exp -m mtgnn -t classification --default --run --dataset macho --gcn_true --buildA_true  # Y

# mtan
pyists exp -m mtan -t classification --default --run --dataset physionet_2012 --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mtan -t classification --default --run --dataset physionet_2019 --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y    
pyists exp -m mtan -t classification --default --run --dataset asas --learn_emb --norm --kl  --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtan -t classification --default --run --dataset linear --learn_emb --norm --kl  --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtan -t classification --default --run --dataset macho --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtan -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtan -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtan -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtan -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --learn_emb --norm --kl --verbose --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y``

# mtsformer
pyists exp -m mtsformer -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mtsformer -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m mtsformer -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtsformer -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtsformer -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtsformer -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtsformer -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtsformer -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m mtsformer -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# muse
pyists exp -m muse -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m muse -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m muse -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m muse -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m muse -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# neural_lsp
pyists exp -m neural_lsp -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m neural_lsp -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m neural_lsp -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m neural_lsp -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m neural_lsp -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# nuscr_net
pyists exp -m nuscr_net -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m nuscr_net -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m nuscr_net -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m nuscr_net -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m nuscr_net -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# prime
pyists exp -m prime -t classification --default --run --dataset physionet_2012 --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m prime -t classification --default --run --dataset physionet_2019 --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m prime -t classification --default --run --dataset asas --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m prime -t classification --default --run --dataset linear --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m prime -t classification --default --run --dataset macho --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m prime -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m prime -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m prime -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m prime -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --learn_emb --classify_pertp --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# raindrop
pyists exp -m raindrop -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m raindrop -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m raindrop -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m raindrop -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m raindrop -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m raindrop -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m raindrop -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m raindrop -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m raindrop -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# rnn 
pyists exp -m rnn -t classification --default --run --dataset physionet_2012 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m rnn -t classification --default --run --dataset physionet_2019 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m rnn -t classification --default --run --dataset asas --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m rnn -t classification --default --run --dataset linear --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m rnn -t classification --default --run --dataset macho --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m rnn -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m rnn -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m rnn -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --batch_first --bias --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# seft
pyists exp -m seft -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m seft -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m seft -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m seft -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m seft -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m seft -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m seft -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m seft -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m seft -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# taiji_irts
pyists exp -m taiji_irts -t classification --default --run --dataset physionet_2012 --use_freq_smoother --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m taiji_irts -t classification --default --run --dataset physionet_2019 --use_freq_smoother --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m taiji_irts -t classification --default --run --dataset asas --use_freq_smoother --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m taiji_irts -t classification --default --run --dataset linear --use_freq_smoother --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m taiji_irts -t classification --default --run --dataset macho --use_freq_smoother --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# timecheat
pyists exp -m timecheat -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m timecheat -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m timecheat -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m timecheat -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m timecheat -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m timecheat -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m timecheat -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m timecheat -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m timecheat -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# tlstm
pyists exp -m tlstm -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m tlstm -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m tlstm -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m tlstm -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m tlstm -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m tlstm -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m tlstm -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m tlstm -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m tlstm -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# tmsde
pyists exp -m ivp_tmsde -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc
pyists exp -m ivp_tmsde -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc
pyists exp -m ivp_tmsde -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy
pyists exp -m ivp_tmsde -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy
pyists exp -m ivp_tmsde -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy

# transformer
pyists exp -m transformer -t classification --default --run --dataset physionet_2012  --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc    # Y
pyists exp -m transformer -t classification --default --run --dataset physionet_2019  --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m transformer -t classification --default --run --dataset asas  --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m transformer -t classification --default --run --dataset linear  --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m transformer -t classification --default --run --dataset macho  --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m transformer -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m transformer -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m transformer -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# twister
pyists exp -m twister -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m twister -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m twister -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m twister -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m twister -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m twister -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m twister -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m twister -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m twister -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y

# warpformer
pyists exp -m warpformer -t classification --default --run --dataset physionet_2012 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m warpformer -t classification --default --run --dataset physionet_2019 --use_optuna --optuna_n_trials 50 --optuna_metric roc_auc  # Y
pyists exp -m warpformer -t classification --default --run --dataset asas --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m warpformer -t classification --default --run --dataset linear --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m warpformer -t classification --default --run --dataset macho --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m warpformer -t classification --default --run --dataset ucr_uea_FaceAll --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m warpformer -t classification --default --run --dataset ucr_uea_ECG5000 --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m warpformer -t classification --default --run --dataset ucr_uea_Strawberry --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y
pyists exp -m warpformer -t classification --default --run --dataset ucr_uea_Yoga --missing_rate 0.2 --noise_rate 0.2 --use_optuna --optuna_n_trials 50 --optuna_metric accuracy  # Y