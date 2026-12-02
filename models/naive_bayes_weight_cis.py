from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "processed" / "Reviews.csv"
REPORTS = ROOT / "reports"
ALPHA = 0.5             
N_BOOTSTRAP = 200       
TOP_N = 20
MIN_COUNTS = [50, 500]  
SEED = 42


def log_ratios(model):
    classes = list(model.classes_)
    positive, negative = classes.index("positive"), classes.index("negative")
    return model.feature_log_prob_[positive] - model.feature_log_prob_[negative]


def main():
    reviews = pd.read_csv(CSV_PATH)
    train_text, _, y_train, _ = train_test_split(
        reviews["Text"], reviews["sentiment"], test_size=0.2, random_state=SEED, stratify=reviews["sentiment"]
    )
    y_train = y_train.to_numpy()

    # 1. Fixed vocabulary: word number i means the same word in every refit.
    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform(train_text)
    words = vectorizer.get_feature_names_out()
    print(f"{X_train.shape[0]} training reviews, {len(words)} words")

    # 2. Weights from all training reviews (should match naive_bayes_word_weights.py exactly).
    full_model = MultinomialNB(alpha=ALPHA).fit(X_train, y_train)
    full_weights = log_ratios(full_model)
    counts = full_model.feature_count_.sum(axis=0).astype(int)

    # 3. Bootstrap: refit on resampled training sets and record every word's weight.
    rng = np.random.default_rng(SEED)
    n_reviews = X_train.shape[0]
    bootstrap_weights = np.empty((N_BOOTSTRAP, len(words)), dtype=np.float32)
    for b in range(N_BOOTSTRAP):
        rows = rng.integers(0, n_reviews, size=n_reviews)  # sample reviews with replacement
        model = MultinomialNB(alpha=ALPHA).fit(X_train[rows], y_train[rows])
        bootstrap_weights[b] = log_ratios(model)
        if (b + 1) % 20 == 0:
            print(f"bootstrap sample {b + 1}/{N_BOOTSTRAP}")

    # 4. Middle 95% of each word's bootstrap weights.
    ci_low, ci_high = np.percentile(bootstrap_weights, [2.5, 97.5], axis=0)

    table = pd.DataFrame({
        "word": words,
        "weight": full_weights,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_width": ci_high - ci_low,
        "count_total": counts,
    })

    for min_count in MIN_COUNTS:
        frequent = table[table["count_total"] >= min_count].sort_values("weight", ascending=False)
        top = frequent.head(TOP_N).assign(direction="positive")
        bottom = frequent.tail(TOP_N).iloc[::-1].assign(direction="negative")
        output = pd.concat([top, bottom]).round(4)

        print(f"\n=== Words seen at least {min_count} times ===")
        print(output.to_string(index=False))

        output_path = REPORTS / f"naive_bayes_Reviews_weight_CIs_min{min_count}.csv"
        output.to_csv(output_path, index=False)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
