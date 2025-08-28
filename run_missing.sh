# # abcg
# for missing_rate in 0.1 ; do
#     for noise_rate in 0.1 0.3 0.5 0.7 0.9 ; do
#         # pyists exp -m abcg -t classification --default --run --dataset physionet_2012 --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
#         # pyists exp -m abcg -t classification --default --run --dataset physionet_2019 --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
#         # pyists exp -m abcg -t classification --default --run --dataset asas --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
#         # pyists exp -m abcg -t classification --default --run --dataset linear --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
#         # pyists exp -m abcg -t classification --default --run --dataset macho --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_Strawberry --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_Strawberry --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

# for missing_rate in 0.3 0.5 0.7 0.9 ; do
#     for noise_rate in 0.1; do
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_Strawberry --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_Strawberry --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

for noise_rate in 0.5 0.7 0.9 ; do
    for missing_rate in 0.1; do
        pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
    done
done

for noise_rate in 0.3 0.5 0.7 0.9 ; do
    for missing_rate in 0.1; do
        pyists exp -m abcg -t classification --default --run --dataset ucr_uea_ECG5000 --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --missing_rate $missing_rate --noise_rate $noise_rate
    done
done

# # lstm
# for missing_rate in 0.1 0.3 0.5 0.7 0.9 ; do
#     for noise_rate in 0.1; do
#         pyists exp -m lstm -t classification --default --run --dataset ucr_uea_Yoga --batch_first --bias --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

# # lstm
# for missing_rate in 0.1; do
#     for noise_rate in 0.3 0.5 0.7 0.9 ; do
#         pyists exp -m lstm -t classification --default --run --dataset ucr_uea_Yoga --batch_first --bias --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

# # # gru_delta_t
# # for missing_rate in 0.1 0.3 0.5 0.7 0.9 ; do
# #     for noise_rate in 0.1 0.3 0.5 0.7 0.9 ; do
# #         pyists exp -m gru_delta_t -t classification --default --run --dataset physionet_2012 --use_time --missing_rate $missing_rate --noise_rate $noise_rate
# #         pyists exp -m gru_delta_t -t classification --default --run --dataset physionet_2019 --use_time --missing_rate $missing_rate --noise_rate $noise_rate
# #         pyists exp -m gru_delta_t -t classification --default --run --dataset asas --use_time --missing_rate $missing_rate --noise_rate $noise_rate
# #         pyists exp -m gru_delta_t -t classification --default --run --dataset linear --use_time --missing_rate $missing_rate --noise_rate $noise_rate
# #         pyists exp -m gru_delta_t -t classification --default --run --dataset macho --use_time --missing_rate $missing_rate --noise_rate $noise_rate
# #     done
# # done

# # # faceall:  {'hidden_size': 64, 'dropout': 0.0, 'lr': 0.005, 'batch_size': 32, 'weight_decay': 0.0001, 'optimizer': 'adam', 'scheduler': 'none'}
# # gru_d
# for missing_rate in 0.1; do
#     for noise_rate in 0.1 0.3 0.5 0.7 0.9 ; do
#         pyists exp -m grud -t classification --default --run --dataset ucr_uea_Yoga --missing_rate $missing_rate --noise_rate $noise_rate --hidden_size 128 --lr 5e-4
#     done
# done

# for missing_rate in 0.3 0.5 0.7 0.9 ; do
#     for noise_rate in 0.1; do
#         pyists exp -m grud -t classification --default --run --dataset ucr_uea_Yoga --missing_rate $missing_rate --noise_rate $noise_rate --hidden_size 128 --lr 5e-4
#     done
# done

# # warpformer
# for missing_rate in 0.1; do
#     for noise_rate in 0.1 0.3 0.5 0.7 0.9 ; do
#         pyists exp -m warpformer -t classification --default --run --dataset ucr_uea_Yoga --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

# for missing_rate in 0.3 0.5 0.7 0.9 ; do
#     for noise_rate in 0.1; do
#         pyists exp -m warpformer -t classification --default --run --dataset ucr_uea_Yoga --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

# mtsformer
# ECG5000: {'n_hidden': 128, 'n_layers': 2, 'n_head': 2, 'dropout': 0.3, 'lr': 0.001, 'batch_size': 32, 'weight_decay': 0.0001, 'optimizer': 'adamw', 'scheduler': 'linear'}. Best is trial 45 with value: 0.9344444444444444.
# Strawberry: {'d_hidden': 64, 'n_layers': 3, 'dropout': 0.1, 'bidirectional': False, 'lr': 0.0001, 'batch_size': 16, 'weight_decay': 1e-05, 'optimizer': 'AdamW', 'scheduler': 'none', 'class_weight': True}
# FaceAll: {'d_hidden': 64, 'n_layers': 3, 'dropout': 0.1, 'bidirectional': False, 'lr': 0.0001, 'batch_size': 16, 'weight_decay': 1e-05, 'optimizer': 'AdamW', 'scheduler': 'none', 'class_weight': True}

# for missing_rate in 0.1; do
#     for noise_rate in 0.1 0.3 0.5 0.7 0.9 ; do
#         pyists exp -m mtsformer -t classification --default --run --dataset asas --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m mtsformer -t classification --default --run --dataset linear --missing_rate $missing_rate --noise_rate $noise_rate
#         pyists exp -m mtsformer -t classification --default --run --dataset macho --missing_rate $missing_rate --noise_rate $noise_rate
#     done
# done

# prime
# ECG5000: {'hidden_size': 32, 'num_heads': 2, 'freq': 10.0, 'dropout': 0.1, 'temp': 0.05, 'lr': 0.001, 'batch_size': 32, 'weight_decay': 1e-06, 'optimizer': 'adam', 'scheduler': 'linear'}
# Strawberry: {'hidden_size': 128, 'num_heads': 2, 'freq': 5.0, 'dropout': 0.2, 'temp': 0.05, 'lr': 0.0005, 'batch_size': 16, 'weight_decay': 1e-05, 'optimizer': 'adam', 'scheduler': 'cosine'}
# FaceAll: {'hidden_size': 32, 'num_heads': 1, 'freq': 10.0, 'dropout': 0.0, 'temp': 0.1, 'lr': 0.0005, 'batch_size': 128, 'weight_decay': 1e-06, 'optimizer': 'adamw', 'scheduler': 'none'}

