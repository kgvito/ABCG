pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func GP --fusion_type ISTA --cnn_type cbam_multi --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func GP --fusion_type ISTA --cnn_type cbam_multi --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func GP --fusion_type ISTA --cnn_type cbam_multi --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func GP --fusion_type CNN --cnn_type cbam_multi --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func GP --fusion_type CNN --cnn_type cbam_multi --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func GP --fusion_type CNN --cnn_type cbam_multi --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func SS --fusion_type CNN --cnn_type cbam_multi --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func SS --fusion_type CNN --cnn_type cbam_multi --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func SS --fusion_type CNN --cnn_type cbam_multi --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func GP --fusion_type CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func GP --fusion_type CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func GP --fusion_type CNN --cnn_type cbam --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func SS --fusion_type CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func SS --fusion_type CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func SS --fusion_type CNN --cnn_type cbam --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func GP --fusion_type CNN --cnn_type tcn --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func GP --fusion_type CNN --cnn_type tcn --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func GP --fusion_type CNN --cnn_type tcn --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --smooth_func SS --fusion_type CNN --cnn_type tcn --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --smooth_func SS --fusion_type CNN --cnn_type tcn --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --smooth_func SS --fusion_type CNN --cnn_type tcn --time_feature

pyists exp -m abcg -t classification --default --run --dataset asas --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset asas --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type tcn --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset linear --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type tcn --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type cbam --time_feature
pyists exp -m abcg -t classification --default --run --dataset macho --bias --is_ca --is_gated --smooth_func GP --fusion_type ISTA+CNN --cnn_type tcn --time_feature
