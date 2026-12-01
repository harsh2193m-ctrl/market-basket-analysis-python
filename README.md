# Market Basket Analysis using Python

## Project objective
This project studies grocery purchase transactions to identify products that are commonly bought together. These patterns can help a store plan product placement, combo offers and cross-selling.

## Tools used
- Python
- Pandas
- Mlxtend (Apriori and association rules)
- Matplotlib

## Files
- `transactions.csv` — sample grocery transaction dataset
- `market_basket_analysis.py` — complete analysis program
- `requirements.txt` — required Python libraries
- `outputs/` — generated results are saved here after running the program

## How to run
1. Install Python 3.
2. Open Command Prompt / terminal in this project folder.
3. Install libraries:
   ```bash
   pip install -r requirements.txt
   ```
4. Run:
   ```bash
   python market_basket_analysis.py
   ```

## What the program does
1. Reads the grocery transactions.
2. Converts each transaction into a one-hot encoded format.
3. Uses the Apriori algorithm to find frequent product combinations.
4. Generates association rules using support, confidence and lift.
5. Saves result tables and a chart in the `outputs` folder.

## Understanding the measures
- **Support:** How often an item combination appears in all transactions.
- **Confidence:** How often the consequent is purchased when the antecedent is purchased.
- **Lift:** How much more likely the consequent is purchased with the antecedent than on its own. A lift above 1 indicates a positive association.

## Dataset note
The included dataset is a small sample dataset created for demonstration and learning. It is not real customer or retailer data. For a stronger business analysis, replace it with a larger authorized transaction dataset.

## Expected business use
A retailer may place frequently associated products near each other, create combo offers, or recommend a complementary product at checkout. Any decision should be validated on a larger real-world dataset.
