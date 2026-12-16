"""Generate the Final Project: League of Legends Match Predictor Jupyter notebook."""

from pathlib import Path
import nbformat as nbf


def build_notebook(output_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Final Project: League of Legends Match Predictor\n\n"
            "This notebook implements a PyTorch logistic regression pipeline to predict "
            "League of Legends match outcomes (`win`: 0 or 1) from in-game statistics."
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 1: Load the Dataset and Preprocess for Training\n\n"
            "Load `league_of_legends_data_large.csv`, split into `X` and `y`, perform an 80/20 "
            "train-test split, standardize features with `StandardScaler`, and convert arrays to "
            "PyTorch tensors using `torch.tensor()`."
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "import numpy as np\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.optim as optim\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.metrics import (\n"
            "    accuracy_score,\n"
            "    confusion_matrix,\n"
            "    classification_report,\n"
            "    roc_curve,\n"
            "    roc_auc_score,\n"
            ")\n\n"
            "torch.manual_seed(42)\n"
            "np.random.seed(42)\n\n"
            "data = pd.read_csv('league_of_legends_data_large.csv')\n"
            "print('Dataset shape:', data.shape)\n"
            "print(data.head())\n\n"
            "X = data.drop('win', axis=1)\n"
            "y = data['win']\n"
            "feature_names = list(X.columns)\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    X.values, y.values, test_size=0.2, random_state=42\n"
            ")\n\n"
            "scaler = StandardScaler()\n"
            "X_train_scaled = scaler.fit_transform(X_train)\n"
            "X_test_scaled = scaler.transform(X_test)\n\n"
            "X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)\n"
            "X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)\n"
            "y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)\n"
            "y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)\n\n"
            "print('X_train_tensor:', X_train_tensor.shape, X_train_tensor.dtype)\n"
            "print('X_test_tensor:', X_test_tensor.shape, X_test_tensor.dtype)\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 2: Implement a Logistic Regression Model in PyTorch\n\n"
            "Define `LogisticRegressionModel` using `nn.Linear(input_dim, 1)` and `torch.sigmoid(self.linear(x))`, "
            "with `nn.BCELoss()` as the binary cross-entropy loss and `optim.SGD` as the optimizer."
        ),
        nbf.v4.new_code_cell(
            "class LogisticRegressionModel(nn.Module):\n"
            "    def __init__(self, input_dim: int):\n"
            "        super().__init__()\n"
            "        self.linear = nn.Linear(input_dim, 1)\n\n"
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        return torch.sigmoid(self.linear(x))\n\n"
            "input_dim = X_train_tensor.shape[1]\n"
            "model = LogisticRegressionModel(input_dim)\n"
            "criterion = nn.BCELoss()\n"
            "optimizer = optim.SGD(model.parameters(), lr=0.01)\n"
            "print(model)\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 3: Train the Logistic Regression Model\n\n"
            "Train the model for 1000 epochs using `optimizer.zero_grad()`, `loss.backward()`, and `optimizer.step()`, "
            "then evaluate training and test accuracy."
        ),
        nbf.v4.new_code_cell(
            "num_epochs = 1000\n"
            "for epoch in range(num_epochs):\n"
            "    model.train()\n"
            "    optimizer.zero_grad()\n"
            "    outputs = model(X_train_tensor)\n"
            "    loss = criterion(outputs, y_train_tensor)\n"
            "    loss.backward()\n"
            "    optimizer.step()\n"
            "    if (epoch + 1) % 200 == 0:\n"
            "        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')\n\n"
            "model.eval()\n"
            "with torch.no_grad():\n"
            "    y_pred_train = (model(X_train_tensor) > 0.5).float()\n"
            "    y_pred_test = (model(X_test_tensor) > 0.5).float()\n\n"
            "train_acc = (y_pred_train.eq(y_train_tensor).sum() / y_train_tensor.shape[0]).item()\n"
            "test_acc = (y_pred_test.eq(y_test_tensor).sum() / y_test_tensor.shape[0]).item()\n"
            "print(f'Baseline Train Accuracy: {train_acc * 100:.2f}%')\n"
            "print(f'Baseline Test Accuracy:  {test_acc * 100:.2f}%')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 4: Model Optimization with L2 Regularization\n\n"
            "Apply L2 regularization using `weight_decay=0.01` in `optim.SGD` and re-evaluate model performance."
        ),
        nbf.v4.new_code_cell(
            "torch.manual_seed(42)\n"
            "model_l2 = LogisticRegressionModel(input_dim)\n"
            "optimizer_l2 = optim.SGD(model_l2.parameters(), lr=0.01, weight_decay=0.01)\n\n"
            "for epoch in range(num_epochs):\n"
            "    model_l2.train()\n"
            "    optimizer_l2.zero_grad()\n"
            "    outputs = model_l2(X_train_tensor)\n"
            "    loss = criterion(outputs, y_train_tensor)\n"
            "    loss.backward()\n"
            "    optimizer_l2.step()\n\n"
            "model_l2.eval()\n"
            "with torch.no_grad():\n"
            "    y_pred_train_prob = model_l2(X_train_tensor).squeeze(1).numpy()\n"
            "    y_pred_test_prob = model_l2(X_test_tensor).squeeze(1).numpy()\n\n"
            "y_pred_train_l2 = (y_pred_train_prob > 0.5).astype(int)\n"
            "y_pred_test_l2 = (y_pred_test_prob > 0.5).astype(int)\n\n"
            "print(f'L2 Train Accuracy: {accuracy_score(y_train, y_pred_train_l2) * 100:.2f}%')\n"
            "print(f'L2 Test Accuracy:  {accuracy_score(y_test, y_pred_test_l2) * 100:.2f}%')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 5: Performance Visualization (Confusion Matrix & ROC Curve)\n\n"
            "Visualize the confusion matrix, print the classification report, and plot the ROC curve with AUC."
        ),
        nbf.v4.new_code_cell(
            "cm = confusion_matrix(y_test, y_pred_test_l2)\n"
            "print('Confusion Matrix:\\n', cm)\n"
            "print('\\nClassification Report:\\n', classification_report(y_test, y_pred_test_l2, zero_division=0))\n\n"
            "fig, ax = plt.subplots(figsize=(5, 4))\n"
            "im = ax.imshow(cm, cmap='Blues')\n"
            "ax.set_title('Confusion Matrix')\n"
            "ax.set_xlabel('Predicted')\n"
            "ax.set_ylabel('Actual')\n"
            "ax.set_xticks([0, 1])\n"
            "ax.set_yticks([0, 1])\n"
            "ax.set_xticklabels(['Loss (0)', 'Win (1)'])\n"
            "ax.set_yticklabels(['Loss (0)', 'Win (1)'])\n"
            "for i in range(2):\n"
            "    for j in range(2):\n"
            "        ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='black')\n"
            "plt.colorbar(im, ax=ax)\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "fpr, tpr, _ = roc_curve(y_test, y_pred_test_prob)\n"
            "roc_auc = roc_auc_score(y_test, y_pred_test_prob)\n"
            "print(f'ROC AUC: {roc_auc:.4f}')\n\n"
            "plt.figure(figsize=(6, 4))\n"
            "plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')\n"
            "plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')\n"
            "plt.xlim([0.0, 1.0])\n"
            "plt.ylim([0.0, 1.05])\n"
            "plt.xlabel('False Positive Rate')\n"
            "plt.ylabel('True Positive Rate')\n"
            "plt.title('Receiver Operating Characteristic (ROC) Curve')\n"
            "plt.legend(loc='lower right')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 6: Save and Load the Trained Model\n\n"
            "Save the trained model state dictionary to disk and verify reloaded predictions match."
        ),
        nbf.v4.new_code_cell(
            "model_path = 'lol_logistic_regression.pth'\n"
            "torch.save(model_l2.state_dict(), model_path)\n\n"
            "loaded_model = LogisticRegressionModel(input_dim)\n"
            "loaded_model.load_state_dict(torch.load(model_path, weights_only=True))\n"
            "loaded_model.eval()\n\n"
            "with torch.no_grad():\n"
            "    loaded_probs = loaded_model(X_test_tensor).squeeze(1).numpy()\n"
            "loaded_acc = accuracy_score(y_test, (loaded_probs > 0.5).astype(int))\n"
            "print(f'Loaded Model Test Accuracy: {loaded_acc * 100:.2f}%')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 7: Hyperparameter Tuning\n\n"
            "Evaluate candidate learning rates `[0.01, 0.05, 0.1]` and identify the learning rate "
            "achieving the highest test accuracy."
        ),
        nbf.v4.new_code_cell(
            "learning_rates = [0.01, 0.05, 0.1]\n"
            "best_lr = None\n"
            "best_acc = -1.0\n"
            "tuning_results = {}\n\n"
            "for lr in learning_rates:\n"
            "    torch.manual_seed(42)\n"
            "    tuned_model = LogisticRegressionModel(input_dim)\n"
            "    tuned_opt = optim.SGD(tuned_model.parameters(), lr=lr, weight_decay=0.01)\n"
            "    for _ in range(1000):\n"
            "        tuned_model.train()\n"
            "        tuned_opt.zero_grad()\n"
            "        loss = criterion(tuned_model(X_train_tensor), y_train_tensor)\n"
            "        loss.backward()\n"
            "        tuned_opt.step()\n"
            "    tuned_model.eval()\n"
            "    with torch.no_grad():\n"
            "        preds = (tuned_model(X_test_tensor).squeeze(1).numpy() > 0.5).astype(int)\n"
            "    acc = accuracy_score(y_test, preds)\n"
            "    tuning_results[lr] = acc\n"
            "    print(f'LR={lr}: Test Accuracy = {acc * 100:.2f}%')\n"
            "    if acc > best_acc:\n"
            "        best_acc = acc\n"
            "        best_lr = lr\n\n"
            "print(f'Best Learning Rate: {best_lr} with Test Accuracy: {best_acc * 100:.2f}%')\n"
        ),
        nbf.v4.new_markdown_cell(
            "## Exercise 8: Feature Importance Evaluation\n\n"
            "Extract the learned linear layer weights, rank features by absolute magnitude, and plot a bar chart."
        ),
        nbf.v4.new_code_cell(
            "weights = model_l2.linear.weight.detach().numpy().flatten()\n"
            "feature_importance = pd.DataFrame({\n"
            "    'Feature': feature_names,\n"
            "    'Importance': weights,\n"
            "    'AbsImportance': np.abs(weights),\n"
            "}).sort_values(by='AbsImportance', ascending=False).reset_index(drop=True)\n\n"
            "print(feature_importance[['Feature', 'Importance']])\n\n"
            "plt.figure(figsize=(8, 4))\n"
            "plt.bar(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')\n"
            "plt.xlabel('Features')\n"
            "plt.ylabel('Weight (Importance)')\n"
            "plt.title('Feature Importance in League of Legends Match Predictor')\n"
            "plt.xticks(rotation=45)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    nbf.write(nb, output_path)


if __name__ == "__main__":
    build_notebook(Path("Final_Project_League_of_Legends_Match_Predictor.ipynb"))
