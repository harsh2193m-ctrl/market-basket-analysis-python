"""
Market Basket Analysis
Finds products frequently purchased together using the Apriori algorithm.
Run: python market_basket_analysis.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load grocery transaction data
data = pd.read_csv(os.path.join(BASE_DIR, "transactions.csv"))
transactions = data["Items"].dropna().apply(
    lambda value: [item.strip() for item in value.split(";") if item.strip()]
).tolist()

# 2. Convert transactions into a one-hot encoded table
encoder = TransactionEncoder()
encoded_array = encoder.fit(transactions).transform(transactions)
basket = pd.DataFrame(encoded_array, columns=encoder.columns_)

# 3. Find frequent itemsets using Apriori
frequent_itemsets = apriori(
    basket, min_support=0.20, use_colnames=True
).sort_values("support", ascending=False)
frequent_itemsets["itemsets"] = frequent_itemsets["itemsets"].apply(
    lambda items: ", ".join(sorted(items))
)
frequent_itemsets.to_csv(
    os.path.join(OUTPUT_DIR, "frequent_itemsets.csv"), index=False
)

# 4. Generate association rules
# Use the encoded frequent itemsets for rule generation.
itemsets_for_rules = apriori(basket, min_support=0.20, use_colnames=True)
if not itemsets_for_rules.empty and itemsets_for_rules["itemsets"].apply(len).max() >= 2:
    rules = association_rules(
        itemsets_for_rules, metric="confidence", min_threshold=0.30
    )
    if not rules.empty:
        rules["antecedents"] = rules["antecedents"].apply(
            lambda items: ", ".join(sorted(items))
        )
        rules["consequents"] = rules["consequents"].apply(
            lambda items: ", ".join(sorted(items))
        )
        rules = rules.sort_values(["confidence", "lift"], ascending=False)
        rules.to_csv(os.path.join(OUTPUT_DIR, "association_rules.csv"), index=False)

        # 5. Visualize the strongest association rules
        top_rules = rules.head(10).copy()
        labels = top_rules["antecedents"] + " -> " + top_rules["consequents"]
        plt.figure(figsize=(10, 6))
        plt.barh(labels, top_rules["confidence"])
        plt.xlabel("Confidence")
        plt.ylabel("Product association")
        plt.title("Top Product Association Rules")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "association_rules.png"), dpi=150)
        plt.close()
        print("\nTop association rules:")
        print(top_rules[["antecedents", "consequents", "support", "confidence", "lift"]].to_string(index=False))
    else:
        print("No association rules found. Try lowering min_support or min_threshold.")
else:
    print("Not enough frequent itemsets to generate rules.")

print("\nFrequent itemsets:")
print(frequent_itemsets.to_string(index=False))
print(f"\nAnalysis complete. Check the '{OUTPUT_DIR}' folder for CSV files and chart.")
