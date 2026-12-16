"""Generate and execute the CRISP-DM Credit Card Fraud Detection notebook."""

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# CRISP-DM Final Project: Credit Card Fraud Detection\n\n"
            "This notebook applies the complete **CRISP-DM Data Science Methodology** to the **Credit Cards** domain."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Business Understanding\n\n"
            "- **Topic**: Credit Cards\n"
            "- **Business Problem**: Payment processors and issuing banks suffer significant financial losses from unauthorized credit card transactions, while overly strict rule-based declines frustrate legitimate customers.\n"
            "- **Data Question**: *Can we accurately predict whether a credit card transaction is fraudulent in real time using transaction amount, hour of day, distance from home, foreign transaction indicator, high-risk merchant indicator, and 24-hour transaction velocity?*\n"
            "- **Objective**: Build a binary classification model that achieves high fraud recall and strong precision-recall performance on imbalanced transaction data."
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Analytic Approach, 3. Data Requirements & 4. Data Collection\n\n"
            "We frame this as a **supervised binary classification** problem (`is_fraud` in `{0, 1}`). "
            "Below we collect a realistic 5,000-transaction dataset using `collect_credit_card_data`."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path.cwd().parent))\n\n"
            "from src.fraud_methodology import (\n"
            "    collect_credit_card_data,\n"
            "    understand_data,\n"
            "    prepare_data,\n"
            "    train_models,\n"
            "    evaluate_model,\n"
            ")\n\n"
            "raw_df = collect_credit_card_data(n_samples=5000, fraud_rate=0.03, random_state=42)\n"
            "raw_df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Data Understanding & Data Preparation\n\n"
            "We inspect missing values, duplicates, invalid negative amounts, and class imbalance, "
            "then clean, impute, split (80/20 stratified), and standardize features."
        ),
        nbf.v4.new_code_cell(
            "summary = understand_data(raw_df)\n"
            "print('Data Understanding Summary:', summary)\n\n"
            "prepared = prepare_data(raw_df, test_size=0.2, random_state=42)\n"
            "print('Train shape:', prepared.X_train.shape, 'Test shape:', prepared.X_test.shape)\n"
            "print('Test fraud count:', int(prepared.y_test.sum()), 'out of', len(prepared.y_test))"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Modeling & 7. Evaluation\n\n"
            "We train both **Logistic Regression** (interpretable baseline) and **Random Forest** "
            "(non-linear ensemble) with `class_weight='balanced'`, and evaluate using ROC-AUC, PR-AUC, "
            "Precision, Recall, F1, and Confusion Matrix."
        ),
        nbf.v4.new_code_cell(
            "models = train_models(prepared, random_state=42)\n"
            "for name, model in models.items():\n"
            "    metrics = evaluate_model(model, prepared.X_test, prepared.y_test)\n"
            "    print(f'=== {name} ===')\n"
            "    for k, v in metrics.items():\n"
            "        print(f'  {k}: {v}')"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb_dir = Path("notebooks")
    nb_dir.mkdir(parents=True, exist_ok=True)
    nb_path = nb_dir / "crisp_dm_credit_card_fraud.ipynb"
    nbf.write(nb, nb_path)

    client = NotebookClient(nb, timeout=60, kernel_name="python3", resources={"metadata": {"path": str(nb_dir.resolve())}})
    client.execute()
    nbf.write(nb, nb_path)
    print(f"Executed and saved {nb_path}")


if __name__ == "__main__":
    main()
