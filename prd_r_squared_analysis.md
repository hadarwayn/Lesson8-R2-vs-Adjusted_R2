# Product Requirements Document
## R² vs Adjusted R² Analysis Tool

### 1. Overview
An interactive educational tool that demonstrates the difference between regular R² and Adjusted R² when adding unnecessary variables to a linear regression model.

### 2. Business Objective
Help students understand how Adjusted R² prevents overfitting by "penalizing" the addition of variables that don't contribute to the model, unlike regular R² which always increases.

### 3. Core Requirements

#### 3.1 Data Generation
- **Synthetic Dataset**: 1000 rows × 50 original variables (X₁...X₅₀)
- **Target Variable (Y)**: Column 51, calculated as:
  - Y = β₀ + β₁X₁ + β₂X₂ + ... + β₅₀X₅₀ + ε
  - β vector is randomly predetermined
- **Epsilon (ε)**: Random noise with varying levels of variance
  - 20 different levels of σ² (noise variance)
  - Suggested range: σ² ∈ [0.1, 10]
  - Generate a separate dataset for each σ² level

#### 3.2 Model Training
- **Implementation**: Pure linear algebra (no sklearn.LinearRegression)
- **Formulas to calculate**:
  - β̂ = (X'X)⁻¹X'Y (OLS solution)
  - R² = 1 - (SSE/SST)
  - Adjusted R² = 1 - ((1-R²)(n-1)/(n-p-1))
- **3 Scenarios**:
  1. Base model: 50 original variables
  2. Extended model: 50 + 20 correlated variables (X₅₁=X₁², X₅₂=X₁×X₂, etc.)
  3. Duplicate model: 50 + 20 identical variables (X₅₁=X₁, X₅₂=X₂, etc.)

#### 3.3 Analysis Requirements
- **Metrics to calculate**:
  - R² for all 20 variance levels
  - Adjusted R² for all 20 variance levels
  - SSE (Sum of Squared Errors)
  - SST (Total Sum of Squares)
  - SSR (Regression Sum of Squares)
  - Number of variables (p)
  - Number of observations (n)

#### 3.4 Visualization Requirements
- **Single combined graph** with 3 curves:
  1. **Blue**: R² as function of Var(ε) - Base model (50 variables)
  2. **Green**: R² as function of Var(ε) - Extended model (70 variables)
  3. **Red**: Adjusted R² as function of Var(ε) - Extended model (70 variables)

- **X-axis**: Variance of Epsilon (σ²)
- **Y-axis**: R² / Adjusted R² values
- **Legend**: Clear description of each curve
- **Grid**: Background grid for readability
- **Title**: "Impact of Adding Unnecessary Variables on R² vs Adjusted R²"

### 4. Technical Specifications

#### 4.1 Data Structure
```python
# Input parameters
n_samples = 1000
n_features_base = 50
n_features_added = 20
n_epsilon_levels = 20
epsilon_variance_range = [0.1, 10]

# Generated data structure
datasets = {
    'epsilon_variance': float,  # σ²
    'X_base': np.array(1000, 50),
    'X_extended': np.array(1000, 70),
    'y': np.array(1000,),
    'beta': np.array(50,)
}
```

#### 4.2 Linear Algebra Implementation
```python
# Manual OLS calculation
def compute_ols_coefficients(X, y):
    """
    β̂ = (X'X)⁻¹X'y
    """
    X_transpose = X.T
    beta = np.linalg.inv(X_transpose @ X) @ X_transpose @ y
    return beta

def compute_r_squared(y_true, y_pred, n, p):
    """
    R² = 1 - SSE/SST
    Adjusted R² = 1 - ((1-R²)(n-1)/(n-p-1))
    """
    SST = np.sum((y_true - np.mean(y_true))**2)
    SSE = np.sum((y_true - y_pred)**2)
    r2 = 1 - (SSE / SST)
    adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))
    return r2, adj_r2
```

#### 4.3 Variable Creation Strategy
**20 additional variables** (choose one option):
- **Option A - Correlated**: X₅₁=X₁×X₂, X₅₂=X₁², X₅₃=X₂², X₅₄=X₃×X₄, etc.
- **Option B - Duplicates**: X₅₁=X₁, X₅₂=X₂, ..., X₇₀=X₂₀
- **Preferred**: Option A (demonstrates real multicollinearity problem)

### 5. Expected Outcomes

#### 5.1 Educational Insights
1. **R² Behavior**:
   - Blue curve (50 variables): Decreases as Var(ε) increases
   - Green curve (70 variables): Higher than blue (artificial boost)
   
2. **Adjusted R² Behavior**:
   - Red curve: Significantly lower than green
   - "Penalizes" unnecessary variables
   - May be lower than even the blue curve

3. **Key Message**:
   - R² always increases when adding variables → misleading
   - Adjusted R² decreases if variables don't contribute → protective mechanism

#### 5.2 Success Metrics
- Clear and understandable graph
- Measurable difference between R² and Adjusted R² in extended model
- Clean, well-documented code
- Runnable code with no external dependencies beyond NumPy and Matplotlib

### 6. Deliverables
1. **Complete Python script**
2. **Interactive graph** (saveable)
3. **Console output** with results:
   - Average R² for each scenario
   - Average Adjusted R² for each scenario
   - Percentage difference
4. **Short README** explaining the code

### 7. Constraints & Assumptions
- **No sklearn**: Use only manual linear algebra
- **Language**: Code in English, comments can be in English
- **Performance**: Execution time < 10 seconds
- **Reproducibility**: Set random seed

### 8. Out of Scope
- Interactive widgets
- Statistical tests (p-values, confidence intervals)
- Cross-validation
- Feature selection algorithms
- Multiple datasets beyond epsilon variance exploration

### 9. Simple Explanation for Non-Technical Users

**What is R²?**
R² tells you how well your model fits the data. Think of it like a grade from 0% to 100%.

**The Problem:**
Regular R² always goes up (or stays the same) when you add more variables to your model, even if those variables are useless. It's like getting extra credit just for writing more words, even if they're nonsense.

**The Solution:**
Adjusted R² is smarter. It punishes you for adding useless variables. If you add a variable that doesn't help, your Adjusted R² actually goes DOWN. It's like a teacher who gives you points for quality, not quantity.

**What This Tool Shows:**
We create fake data and show 3 lines on a graph:
- **Blue line**: Good model with 50 useful variables
- **Green line**: Model with 50 useful + 20 useless variables (R² looks good!)
- **Red line**: Same model but with Adjusted R² (shows the truth - it's worse!)

The graph proves that you shouldn't trust R² alone - you need Adjusted R² to avoid being fooled.