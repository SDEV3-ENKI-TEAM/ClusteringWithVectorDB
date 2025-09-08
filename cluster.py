import umap
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator
from sklearn.metrics import silhouette_score

def perform_clustering(embeddings, min_samples=5, n_components=10):
    print(f"UMAP으로 차원 축소 ({embeddings.shape[1]} -> {n_components})")
    reducer = umap.UMAP(
        n_neighbors=15 if len(embeddings) > 15 else len(embeddings) - 1,
        n_components=n_components, min_dist=0.0, metric='cosine', random_state=42
    )
    low_dim_embeddings = reducer.fit_transform(embeddings)
    
    
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors_fit = neighbors.fit(low_dim_embeddings)
    distances, _ = neighbors_fit.kneighbors(low_dim_embeddings)
    sorted_distances = np.sort(distances[:, min_samples - 1], axis=0)
    
    kneedle = KneeLocator(range(len(sorted_distances)), sorted_distances, curve='convex', direction='increasing')
    estimated_eps = kneedle.elbow_y if kneedle.elbow_y else np.median(sorted_distances)
    
    dbscan = DBSCAN(eps=estimated_eps, min_samples=min_samples)
    labels = dbscan.fit_predict(low_dim_embeddings)
    
    num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"클러스터링 완료: 총 {num_clusters}개의 클러스터")

    if num_clusters > 1:
        # 노이즈 포인트를 제외한 데이터와 레이블만 선택
        non_noise_mask = labels != -1
        non_noise_embeddings = low_dim_embeddings[non_noise_mask]
        non_noise_labels = labels[non_noise_mask]
        
        # 실루엣 지수 계산
        score = silhouette_score(non_noise_embeddings, non_noise_labels)
        print(f" 실루엣 지수 (Silhouette Score): {score:.4f} (1에 가까울수록 좋음)")
    else:
        print("  실루엣 지수: 클러스터가 1개 이하이므로 계산할 수 없습니다.")
    
    return labels
