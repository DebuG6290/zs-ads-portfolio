-- Establish the article-sentence grain and denominator.
SELECT COUNT(*) AS pairs, COUNT(DISTINCT pmid) AS articles,
       COUNT(DISTINCT sentence_sha256) AS fingerprints,
       SUM(label) AS all_positives
FROM ade;

-- Replay the confusion counts at the fixed validation cutoff.
SELECT SUM(CASE WHEN label=1 AND queued=1 THEN 1 ELSE 0 END) AS tp,
       SUM(CASE WHEN label=0 AND queued=1 THEN 1 ELSE 0 END) AS fp,
       SUM(CASE WHEN label=1 AND queued=0 THEN 1 ELSE 0 END) AS fn,
       SUM(CASE WHEN label=0 AND queued=0 THEN 1 ELSE 0 END) AS tn
FROM ade;

-- Use the saved rank and count all positives independently.
WITH top_k AS (
    SELECT rank, label FROM ade ORDER BY rank LIMIT 500
), totals AS (
    SELECT SUM(label) AS all_positive FROM ade
)
SELECT COUNT(*) AS reviewed, SUM(top_k.label) AS relevant,
       1.0 * SUM(top_k.label) / NULLIF(COUNT(*), 0) AS precision_at_k,
       1.0 * SUM(top_k.label) / NULLIF(MAX(all_positive), 0) AS recall_at_k
FROM top_k CROSS JOIN totals;

-- Filter budgets after running the window over all rows.
WITH curve AS (
    SELECT rank, SUM(label) OVER (ORDER BY rank ROWS UNBOUNDED PRECEDING) AS found,
           SUM(label) OVER () AS all_positive
    FROM ade
)
SELECT rank AS budget, found,
       1.0 * found / rank AS precision,
       1.0 * found / NULLIF(all_positive, 0) AS recall
FROM curve WHERE rank IN (100, 250, 500, 750, 1016, 1049)
ORDER BY rank;
