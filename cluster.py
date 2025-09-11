import json, umap, argparse
from dotenv import load_dotenv
from collections import defaultdict
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator
from sklearn.metrics import silhouette_score, davies_bouldin_score
from db_setup import embedding_model, collection
from search import search_log

load_dotenv()

# (전처리+자연어 요약된)로그 불러오기
def load_summaries(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            data = json.load(f)
        print("Success load items\n")
        return [item for item in data if 'summary' in item and item['summary']]
    except Exception as e:
        print(f" 파일 로드 오류: {filepath} - {e}")
        return None
    
def perform_clustering(embeddings, min_samples=5, n_components=10):
    print(f"UMAP으로 차원 축소 ({embeddings.shape[1]} -> {n_components})")
    reducer = umap.UMAP(
        n_neighbors=5 if len(embeddings) > 15 else len(embeddings) - 1,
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
        
        # 평가 지표
        score = silhouette_score(non_noise_embeddings, non_noise_labels)
        print(f" 실루엣 지수 (Silhouette Score): {score:.4f} (1에 가까울수록 좋음)")

        dbi_score = davies_bouldin_score(non_noise_embeddings, non_noise_labels)
        print(f" 데이비스-볼딘 인덱스 (DBI): {dbi_score:.4f} (0에 가까울수록 좋음)")
    else:
        print("  실루엣 지수: 클러스터가 1개 이하이므로 계산할 수 없습니다.")
    
    return labels


# 클러스터링 결과 txt 파일에 저장
def save_clusters_to_txt(summaries, labels, items, filename="clustering_result.txt"):
    clusters = defaultdict(list)
    for item, summary, label in zip(items, summaries, labels):
        clusters[label].append((summary, item.get('source_file', 'N/A')))

    sorted_clusters = sorted(clusters.items())

    with open(filename, 'w', encoding='utf-8') as f:
        f.write("--- 📊 클러스터링 결과 보고서 ---\n\n")

        num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        num_noise = list(labels).count(-1)

        f.write(f"총 {num_clusters}개의 클러스터와 {num_noise}개의 노이즈 포인트\n\n")

        for label, grouped_items in sorted_clusters:
            if label == -1:
                f.write(f"### 🗑️ 노이즈 (Noise) 포인트 ({len(grouped_items)}개) ###\n")
            else:
                f.write(f"### 📦 클러스터 {label} ({len(grouped_items)}개) ###\n")

            for summary, source in grouped_items:
                f.write(f"  - (출처: {source}) {summary.splitlines()[0]}...\n")
            f.write("-" * 20 + "\n")
    print(f"✅ 클러스터링 결과가 '{filename}' 파일에 저장되었습니다.")

# 데이터 로드해서 클러스터링 후 클러스터 ID를 메타데이터로 벡터 DB에 저장
# 여기서 클러스터 ID는 어떤 그룹에 속하는지를 나타내는 레이블 번호
def build_database(data_filepath):

    items = load_summaries(data_filepath)
    if not items: 
        print("Could not find data from file\n")
        return
    
    summaries = [item['summary'] for item in items]
    embeddings = embedding_model.encode(summaries, show_progress_bar=True)

    # dbscan 클러스터링
    cluster_labels = perform_clustering(embeddings)
    if cluster_labels is None: return

    save_clusters_to_txt(summaries, cluster_labels, items)

    metadatas = []
    for item, label in zip(items, cluster_labels):
        
        meta = {
            'source_file': item['source_file'], 
            'cluster_id': int(label),
            'behavior_type': 'malicious' # 실제 라벨로 변경 필요, 현재 트레이스 파일은 악성 행위이므로 전체 malicious로 저장
        }
        metadatas.append(meta)

    ids = [f"id_{i}" for i in range(len(summaries))]
    
    collection.add(
        embeddings=embeddings.tolist(),
        documents=summaries,
        metadatas=metadatas,
        ids=ids
    )

def main():
    parser = argparse.ArgumentParser(description="위협 인텔리전스 벡터 DB를 빌드, 쿼리, 확장하는 시스템입니다.")
    subparsers = parser.add_subparsers(dest="command", required=True, help="실행할 명령: 'build' 또는 'query' 또는 'add'")

    parser_build = subparsers.add_parser('build', help="데이터셋으로 위협 인텔리전스 DB를 구축합니다.")
    parser_build.add_argument("--datapath", required=True, help="JSON 파일 경로")

    parser_add = subparsers.add_parser('add', help="새로운 로그를 분류한 뒤, 유사 사례를 검색합니다.")
    parser_add.add_argument("--log", required=True, help="분석하고 DB에 추가할 새로운 로그 요약 문장")
    parser_add.add_argument("--top_k", type=int, default=3, help="가장 유사한 결과 N개를 보여줍니다.")

    args = parser.parse_args()

    if args.command == "build":
        build_database(args.datapath)
    elif args.command == "add":
        search_log(args.log, args.top_k)

if __name__ == "__main__":
    main()
