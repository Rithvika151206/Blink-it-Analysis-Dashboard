    scores = cross_val_score(
        trained_models[name], X_train, y_train,
        cv=cv, scoring="r2", n_jobs=-1
    )
    print(name, "CV R2 mean:", round(scores.mean(), 4),
          "std:", round(scores.std(), 4))

# Save best model by test RMSE
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]
joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_sales_model.joblib"))
print("\nSaved best model:", best_name)

# Actual vs predicted graph
best_predictions = best_model.predict(X_test)
plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=best_predictions, alpha=0.45)
lims = [
    min(y_test.min(), best_predictions.min()),
    max(y_test.max(), best_predictions.max())
]
plt.plot(lims, lims, "--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted Sales ({best_name})")
save_plot("20_actual_vs_predicted.png")

# Residual plot
residuals = y_test - best_predictions
plt.figure(figsize=(8, 5))
sns.scatterplot(x=best_predictions, y=residuals, alpha=0.4)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Sales")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Regression Residual Plot")
save_plot("21_regression_residuals.png")

# -------------------- 8. MACHINE LEARNING: K-MEANS CLUSTERING --------------------
# Unsupervised learning: no target column is used.
cluster_features = [
    "Item Type", "Item Fat Content", "Outlet Location Type",
    "Outlet Size", "Outlet Type", "Outlet Establishment Year",
    "Item Visibility", "Item Weight", "Rating"
]
cluster_df = df[cluster_features].copy()

cluster_cat = cluster_df.select_dtypes(include="object").columns.tolist()
cluster_num = cluster_df.select_dtypes(include=np.number).columns.tolist()

cluster_preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), cluster_num),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), cluster_cat)
])

cluster_matrix = cluster_preprocessor.fit_transform(cluster_df)

# Test k values with silhouette score
print("\n========== K-MEANS CLUSTER SELECTION ==========")
silhouette_results = []
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(cluster_matrix)
    # Silhouette on a sample keeps computation manageable
    score = silhouette_score(
        cluster_matrix, labels,
        sample_size=min(2000, len(labels)),
        random_state=RANDOM_STATE
    )
    silhouette_results.append((k, score))
    print(f"k={k}, silhouette={score:.4f}")

best_k = max(silhouette_results, key=lambda x: x[1])[0]
kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
df["Cluster"] = kmeans.fit_predict(cluster_matrix)

print("\nSelected number of clusters:", best_k)
print("\nCluster sizes:\n", df["Cluster"].value_counts().sort_index())
print("\nCluster sales profile:\n",
      df.groupby("Cluster").agg(
          Records=("Sales", "size"),
          Total_Sales=("Sales", "sum"),
          Average_Sales=("Sales", "mean"),
          Average_Rating=("Rating", "mean"),
          Average_Visibility=("Item Visibility", "mean")
      ).round(2))

df.to_csv(os.path.join(OUTPUT_DIR, "blinkit_with_clusters.csv"), index=False)
joblib.dump(
    {"preprocessor": cluster_preprocessor, "model": kmeans},
    os.path.join(OUTPUT_DIR, "kmeans_clustering_model.joblib")
)

# PCA visualization of clusters (2D projection)
pca = PCA(n_components=2, random_state=RANDOM_STATE)
cluster_2d = pca.fit_transform(cluster_matrix.toarray()
                               if hasattr(cluster_matrix, "toarray")
                               else cluster_matrix)
plt.figure(figsize=(9, 6))
sns.scatterplot(
    x=cluster_2d[:, 0], y=cluster_2d[:, 1],
    hue=df["Cluster"], palette="tab10", alpha=0.55, s=25
)
plt.title("K-Means Product-Outlet Record Segments (PCA View)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
save_plot("22_kmeans_clusters_pca.png")

# -------------------- 9. FINAL OUTPUT --------------------
print("\nAnalysis completed.")
print("Charts, cleaned data, model comparison and trained models are in:",
      OUTPUT_DIR)
