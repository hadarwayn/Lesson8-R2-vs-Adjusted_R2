# R² vs Adjusted R² Analysis Tool

### What This Does
This tool is a simple educational program that clearly demonstrates why Adjusted R² is a more reliable metric than the standard R² when evaluating a linear regression model.

It shows that while regular R² will always increase when you add more variables (even useless ones), Adjusted R² penalizes the model for adding variables that don't actually improve it.

### Installation (for WSL)
1.  **Navigate to the project folder:**
    ```bash
    cd /mnt/c/2025AIDEV/L8/R2-vs-Adjusted_R2
    ```
2.  **Install required Python packages:**
    ```bash
    pip3 install -r requirements.txt
    ```

### How to Run
Simply run the main script from your terminal:
```bash
python3 main.py