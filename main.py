# ==============================================================================
# SECTION 1: IMPORTS
# We're bringing in our tools: NumPy for math and Matplotlib for graphing.
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# SECTION 2: CONSTANTS
# These are the main settings for our experiment. Changing them here
# changes the entire experiment.
# ==============================================================================
RANDOM_SEED = 42              # Use the same seed for reproducible results every time.
N_SAMPLES = 1000              # Number of data points (rows in our spreadsheet).
N_FEATURES_BASE = 50          # Number of original, useful variables.
N_FEATURES_ADDITIONAL = 20    # Number of useless variables we'll add to fool R².
N_LEVELS = 20                 # Number of different noise levels to test.

# ==============================================================================
# SECTION 3: DATA GENERATION FUNCTIONS (Task T001)
# These functions create the fake data we'll use for our tests.
# ==============================================================================

def generate_X_matrix(n_samples, n_features):
    """Creates a table of random numbers (our X variables)."""
    # Add a column of ones for the intercept (the 'b' in y=mx+b)
    X = np.random.rand(n_samples, n_features - 1)
    return np.c_[np.ones(n_samples), X]

def generate_beta_vector(n_features):
    """Creates the 'true' relationship coefficients between X and Y."""
    return np.random.uniform(-2, 2, n_features)

def generate_epsilon(n_samples, variance):
    """Creates random noise/errors."""
    # The 'scale' is the standard deviation, which is the sqrt of variance.
    return np.random.normal(0, np.sqrt(variance), n_samples)

def generate_y(X, beta, epsilon):
    """Creates the Y values using the formula: Y = X * beta + noise."""
    return X @ beta + epsilon

def add_correlated_features(X, n_additional):
    """Adds useless columns that are just combinations of existing columns."""
    n_samples, n_features = X.shape
    X_extended = np.copy(X)
    
    for i in range(n_additional):
        # Pick two random original columns to combine
        col1_idx = np.random.randint(1, n_features)
        col2_idx = np.random.randint(1, n_features)
        
        # Create a new useless feature, e.g., by multiplying two columns
        new_feature = X[:, col1_idx] * X[:, col2_idx]
        
        # Add the new column to our extended matrix
        X_extended = np.c_[X_extended, new_feature]
        
    return X_extended

# ==============================================================================
# SECTION 4: OLS REGRESSION FUNCTIONS (Task T002)
# These functions perform the linear regression math from scratch.
# ==============================================================================

def compute_ols_coefficients(X, y):
    """Finds the best-fit coefficients using the OLS formula: β̂ = (X'X)⁻¹X'y."""
    try:
        # This is the direct translation of the math formula into NumPy code
        return np.linalg.inv(X.T @ X) @ X.T @ y
    except np.linalg.LinAlgError:
        # Add a tiny bit of regularization if the matrix is singular (a rare math issue)
        identity = np.eye(X.shape[1])
        return np.linalg.inv(X.T @ X + 1e-8 * identity) @ X.T @ y

def predict(X, beta_hat):
    """Makes predictions using the formula: ŷ = Xβ̂."""
    return X @ beta_hat

def compute_r_squared(y_true, y_pred):
    """Calculates regular R² = 1 - SSE/SST."""
    # SST: Total Sum of Squares (total variance in y)
    sst = np.sum((y_true - np.mean(y_true))**2)
    # SSE: Sum of Squared Errors (how wrong our predictions are)
    sse = np.sum((y_true - y_pred)**2)
    
    # Avoid division by zero if SST is 0
    if sst == 0: return 1.0
    
    r2 = 1 - (sse / sst)
    return r2

def compute_adjusted_r_squared(r2, n, p):
    """Calculates Adjusted R² which penalizes extra variables."""
    # n = number of samples, p = number of features
    # This formula directly implements the math for adjusted R²
    return 1 - ((1 - r2) * (n - 1) / (n - p - 1))

# ==============================================================================
# SECTION 5: EXPERIMENT RUNNER FUNCTIONS (Task T003)
# These functions manage and run the simulation.
# ==============================================================================

def generate_epsilon_variances():
    """Create 20 different noise levels, spaced out on a log scale."""
    return np.logspace(np.log10(0.1), np.log10(10), N_LEVELS)

def run_single_experiment(variance, X_base, beta_true, X_extended):
    """Runs one complete test for a specific noise level."""
    n_samples = X_base.shape[0]
    
    # 1. Generate noise and create Y
    epsilon = generate_epsilon(n_samples, variance)
    y = generate_y(X_base, beta_true, epsilon)
    
    # 2. Train and evaluate the BASE model (50 variables)
    beta_hat_base = compute_ols_coefficients(X_base, y)
    y_pred_base = predict(X_base, beta_hat_base)
    r2_base = compute_r_squared(y, y_pred_base)
    
    # 3. Train and evaluate the EXTENDED model (70 variables)
    beta_hat_extended = compute_ols_coefficients(X_extended, y)
    y_pred_extended = predict(X_extended, beta_hat_extended)
    r2_extended = compute_r_squared(y, y_pred_extended)
    adj_r2_extended = compute_adjusted_r_squared(r2_extended, n_samples, X_extended.shape[1])
    
    return {
        'variance': variance,
        'r2_base': r2_base,
        'r2_extended': r2_extended,
        'adj_r2_extended': adj_r2_extended
    }

def run_all_experiments():
    """Runs all 20 experiments and collects the results."""
    print("Starting experiment...")
    print(f"Configuration: {N_SAMPLES} samples, {N_FEATURES_BASE} base features, {N_FEATURES_ADDITIONAL} useless features.")
    
    np.random.seed(RANDOM_SEED)
    
    # 1. Create the base data
    print("Generating base data...")
    X_base = generate_X_matrix(N_SAMPLES, N_FEATURES_BASE)
    beta_true = generate_beta_vector(N_FEATURES_BASE)
    X_extended = add_correlated_features(X_base, N_FEATURES_ADDITIONAL)
    
    # 2. Get noise levels and run experiments
    variances = generate_epsilon_variances()
    results = []
    
    print("Running experiments across 20 noise levels...")
    for i, variance in enumerate(variances):
        result = run_single_experiment(variance, X_base, beta_true, X_extended)
        results.append(result)
        print(f"  Completed {i + 1}/{N_LEVELS}...")
        
    print("All experiments completed!")
    return results

# ==============================================================================
# SECTION 6: VISUALIZATION FUNCTION (Task T004)
# This function creates our graph.
# ==============================================================================

def plot_results(results):
    """Creates a graph with 3 lines showing the key insight."""
    # Extract data for plotting
    variances = [r['variance'] for r in results]
    r2_base = [r['r2_base'] for r in results]
    r2_extended = [r['r2_extended'] for r in results]
    adj_r2_extended = [r['adj_r2_extended'] for r in results]

    plt.figure(figsize=(12, 8))
    
    # Plot the three lines
    plt.plot(variances, r2_base, 'o-', label=f'R² with {N_FEATURES_BASE} variables (Baseline)', color='blue')
    plt.plot(variances, r2_extended, 'o-', label=f'R² with {N_FEATURES_BASE + N_FEATURES_ADDITIONAL} variables (Misleading)', color='green')
    plt.plot(variances, adj_r2_extended, 'o-', label=f'Adjusted R² with {N_FEATURES_BASE + N_FEATURES_ADDITIONAL} variables (Honest)', color='red')
    
    # Make the graph easy to read
    plt.title('Impact of Adding Unnecessary Variables on R² vs Adjusted R²', fontsize=16)
    plt.xlabel('Variance of Noise (How noisy the data is)', fontsize=12)
    plt.ylabel('R² or Adjusted R² Value', fontsize=12)
    plt.xscale('log') # Use a log scale for the x-axis for better visibility
    plt.grid(True, which="both", ls="--")
    plt.legend(fontsize=12)
    plt.ylim(bottom=-0.1, top=1.1) # Set Y-axis limits
    
    # Save and show the plot
    plt.savefig('r_squared_comparison.png', dpi=300)
    print("\nGraph saved as 'r_squared_comparison.png'")
    plt.show()

# ==============================================================================
# SECTION 7: REPORTING FUNCTIONS (Task T005)
# These functions calculate and display the final text report.
# ==============================================================================

def compute_summary_stats(results):
    """Calculates average values across all experiments."""
    avg_r2_base = np.mean([r['r2_base'] for r in results])
    avg_r2_extended = np.mean([r['r2_extended'] for r in results])
    avg_adj_r2_extended = np.mean([r['adj_r2_extended'] for r in results])

    # Calculate percentage changes
    increase_r2 = ((avg_r2_extended - avg_r2_base) / avg_r2_base) * 100
    decrease_adj_r2 = ((avg_adj_r2_extended - avg_r2_extended) / avg_r2_extended) * 100
    
    return {
        'avg_r2_base': avg_r2_base,
        'avg_r2_extended': avg_r2_extended,
        'avg_adj_r2_extended': avg_adj_r2_extended,
        'increase_r2': increase_r2,
        'decrease_adj_r2': decrease_adj_r2
    }

def print_report(stats):
    """Displays the final results in a nice, readable format."""
    print("\n" + "="*70)
    print("EXPERIMENT RESULTS")
    print("="*70 + "\n")
    
    print(f"Base Model ({N_FEATURES_BASE} variables):")
    print(f"  Average R²: {stats['avg_r2_base']:.4f}\n")
    
    print(f"Extended Model ({N_FEATURES_BASE + N_FEATURES_ADDITIONAL} variables):")
    print(f"  Average R²:          {stats['avg_r2_extended']:.4f} ({stats['increase_r2']:+.2f}%)")
    print(f"  Average Adjusted R²: {stats['avg_adj_r2_extended']:.4f} ({stats['decrease_adj_r2']:.2f}%)\n")
    
    print("-"*70)
    print("KEY INSIGHTS:")
    print("-"*70)
    print(f"✓ Adding {N_FEATURES_ADDITIONAL} unnecessary variables artificially increased R² by {stats['increase_r2']:.1f}%.")
    print(f"✓ However, Adjusted R² correctly penalized the model, showing a drop of {abs(stats['decrease_adj_r2']):.1f}%.")
    print("✓ This proves Adjusted R² is a more reliable metric for model comparison!")
    print("="*70)

# ==============================================================================
# SECTION 8: MAIN FUNCTION (Task T006)
# This is the main driver that calls all other functions in order.
# ==============================================================================

def main():
    """The main function to run the entire program."""
    # 1. Run all experiments
    results = run_all_experiments()
    
    # 2. Compute summary stats and print the report
    stats = compute_summary_stats(results)
    print_report(stats)
    
    # 3. Create and show the graph
    plot_results(results)

if __name__ == '__main__':
    # This line makes sure the main() function is called only when
    # you run the script directly.
    main()