for missing_rate in 0.1 ; do
    for noise_rate in 0.1 0.3 0.5 0.7 0.9 ; do
        pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
        pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
    done
done

for missing_rate in 0.3 0.5 0.7 0.9 ; do
    for noise_rate in 0.1; do
        pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func SS --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
        pyists exp -m abcg -t classification --default --run --dataset ucr_uea_FaceAll --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam_multi --time_feature --missing_rate $missing_rate --noise_rate $noise_rate
    done
done
