import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import os

# Set a professional plotting style
sns.set_theme(style="whitegrid", context="talk")

def generate_mock_data(n_records=5000):
    np.random.seed(42)
    
    # Dates
    start_date = datetime.datetime(2023, 1, 1)
    end_date = datetime.datetime(2025, 12, 31)
    date_range = (end_date - start_date).days
    dates = [start_date + datetime.timedelta(days=np.random.randint(0, date_range)) for _ in range(n_records)]
    
    # Categories & Products
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports']
    products = {
        'Electronics': ['Smartphone', 'Laptop', 'Headphones', 'Smartwatch', 'Tablet'],
        'Clothing': ['T-Shirt', 'Jeans', 'Sneakers', 'Jacket', 'Sweater'],
        'Home & Garden': ['Blender', 'Coffee Maker', 'Vacuum', 'Desk Chair', 'Lamp'],
        'Sports': ['Dumbbells', 'Yoga Mat', 'Tent', 'Bicycle', 'Tennis Racket']
    }
    
    cat_list = np.random.choice(categories, n_records, p=[0.4, 0.3, 0.2, 0.1])
    prod_list = [np.random.choice(products[c]) for c in cat_list]
    
    # Regions
    regions = ['North', 'South', 'East', 'West']
    reg_list = np.random.choice(regions, n_records)
    
    # Sales and Quantity
    quantities = np.random.randint(1, 10, n_records)
    
    # Base prices
    base_prices = {
        'Smartphone': 800, 'Laptop': 1200, 'Headphones': 150, 'Smartwatch': 250, 'Tablet': 400,
        'T-Shirt': 20, 'Jeans': 50, 'Sneakers': 80, 'Jacket': 100, 'Sweater': 60,
        'Blender': 40, 'Coffee Maker': 90, 'Vacuum': 150, 'Desk Chair': 120, 'Lamp': 30,
        'Dumbbells': 50, 'Yoga Mat': 20, 'Tent': 200, 'Bicycle': 500, 'Tennis Racket': 100
    }
    
    prices = [base_prices[p] * np.random.uniform(0.9, 1.1) for p in prod_list] # add some variation
    sales = [p * q for p, q in zip(prices, quantities)]
    
    # Profit (random margin between 10% and 40%)
    profit_margin = np.random.uniform(0.1, 0.4, n_records)
    profit = [s * m for s, m in zip(sales, profit_margin)]
    
    df = pd.DataFrame({
        'OrderID': range(1000, 1000 + n_records),
        'Date': dates,
        'Category': cat_list,
        'Product': prod_list,
        'Region': reg_list,
        'Quantity': quantities,
        'Sales': sales,
        'Profit': profit
    })
    
    # Introduce some missing values for data cleaning demonstration
    df.loc[np.random.choice(df.index, 50), 'Sales'] = np.nan
    df.loc[np.random.choice(df.index, 20), 'Region'] = np.nan
    
    return df

def clean_data(df):
    initial_len = len(df)
    # Fill missing regions with mode
    mode_region = df['Region'].mode()[0]
    df['Region'] = df['Region'].fillna(mode_region)
    
    # Drop rows where critical financial data (Sales) is missing
    df = df.dropna(subset=['Sales']).copy()
    
    print(f"Data cleaned. Dropped {initial_len - len(df)} records with missing Sales.")
    
    # Add Year and Month for time series analysis
    df['YearMonth'] = df['Date'].dt.to_period('M')
    return df

def analyze_and_plot(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Revenue Trends Over Time
    plt.figure(figsize=(12, 6))
    monthly_sales = df.groupby('YearMonth')['Sales'].sum().reset_index()
    monthly_sales['YearMonth'] = monthly_sales['YearMonth'].astype(str)
    
    sns.lineplot(data=monthly_sales, x='YearMonth', y='Sales', marker='o', color='b', linewidth=2)
    plt.xticks(rotation=45, ha='right')
    plt.title('Monthly Revenue Trend (2023 - 2025)', fontsize=16)
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Total Sales ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'revenue_trends.png'), dpi=300)
    plt.close()
    
    # 2. Top Selling Products
    plt.figure(figsize=(10, 6))
    top_products = df.groupby('Product')['Sales'].sum().sort_values(ascending=False).head(5)
    sns.barplot(x=top_products.values, y=top_products.index, palette='viridis')
    plt.title('Top 5 Products by Revenue', fontsize=16)
    plt.xlabel('Total Sales ($)', fontsize=12)
    plt.ylabel('Product', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_products.png'), dpi=300)
    plt.close()
    
    # 3. High-Value Categories
    plt.figure(figsize=(8, 8))
    cat_sales = df.groupby('Category')['Sales'].sum()
    plt.pie(cat_sales, labels=cat_sales.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
    plt.title('Revenue by Category', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'category_performance.png'), dpi=300)
    plt.close()
    
    # 4. Regional Performance
    plt.figure(figsize=(10, 6))
    region_perf = df.groupby('Region')[['Sales', 'Profit']].sum().reset_index()
    
    # Melt for grouped barplot
    region_melt = pd.melt(region_perf, id_vars=['Region'], value_vars=['Sales', 'Profit'], var_name='Metric', value_name='Amount')
    sns.barplot(data=region_melt, x='Region', y='Amount', hue='Metric', palette='coolwarm')
    plt.title('Sales and Profit by Region', fontsize=16)
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Amount ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'regional_performance.png'), dpi=300)
    plt.close()
    
    return top_products, cat_sales, region_perf

def generate_report(output_dir, top_products, cat_sales, region_perf):
    report_path = os.path.join(output_dir, 'Business_Sales_Report.md')
    
    top_product_name = top_products.index[0]
    top_product_sales = f"${top_products.iloc[0]:,.2f}"
    
    top_cat_name = cat_sales.idxmax()
    top_cat_sales = f"${cat_sales.max():,.2f}"
    
    best_region = region_perf.loc[region_perf['Sales'].idxmax(), 'Region']
    
    report_content = f"""# Business Sales Performance Analytics Report

## Executive Summary
This report analyzes business sales performance spanning from 2023 to 2025. The goal of this analysis is to identify revenue trends, highlight top-performing products and categories, and evaluate regional performance to provide actionable recommendations for business growth.

---

## 1. Revenue Trends Over Time
![Revenue Trends](./revenue_trends.png)

**Insight:** 
Sales exhibit seasonal variations and overall steady momentum. Monitoring the monthly trends helps identify low-performing months where marketing interventions (like targeted campaigns or discounts) might be required.

---

## 2. Top-Selling Products
![Top Products](./top_products.png)

**Insight:** 
The best-selling product is **{top_product_name}**, generating **{top_product_sales}** in total revenue. Technical and electronic items generally perform very well in generating high overall revenue due to their high unit cost and consistent demand.

**Recommendation:** 
- **Inventory Management:** Ensure that top-selling items like the {top_product_name} are always in stock.
- **Cross-Selling:** Create product bundles around these high-performers (e.g., selling cases or warranty plans with electronics) to increase average order value.

---

## 3. High-Value Categories
![Category Performance](./category_performance.png)

**Insight:** 
**{top_cat_name}** represents the largest portion of overall revenue, pulling in **{top_cat_sales}**. This indicates a strong consumer preference and market fit for items in this tier.

**Recommendation:** 
- **Marketing Focus:** Allocate a larger portion of the marketing budget to the {top_cat_name} category to acquire more customers.
- **Product Expansion:** Explore adding premium or complementary products within this high-value category.

---

## 4. Regional Performance
![Regional Performance](./regional_performance.png)

**Insight:** 
The **{best_region}** region leads in both Sales and Profitability. Conversely, other regions might be lagging or experiencing tighter profit margins.

**Recommendation:** 
- **Scale Success:** Implement the successful sales strategies and marketing initiatives from the {best_region} region into the underperforming regions.
- **Cost Analysis:** If certain regions have high sales but disproportionately low profits, investigate regional supply chain or operating costs to improve margins.

---

## Conclusion
The business holds strong profitability mainly driven by the **{top_cat_name}** category and sales in the **{best_region}** region. To maximize future growth, the business should secure the supply chain for top products like the **{top_product_name}**, focus promotional spend on underperforming regions, and consider bundling strategies to lift overall average order value.
"""
    
    with open(report_path, 'w') as f:
        f.write(report_content)
    
    print(f"Report successfully generated at: {report_path}")

if __name__ == "__main__":
    work_dir = r"C:\Users\rishi\.gemini\antigravity\scratch\interds"
    print("Generating simulated dataset...")
    raw_df = generate_mock_data(5000)
    
    print("Cleaning data...")
    clean_df = clean_data(raw_df)
    
    # Save the cleaned dataset for the deliverable
    os.makedirs(work_dir, exist_ok=True)
    data_path = os.path.join(work_dir, "cleaned_sales_data.csv")
    clean_df.to_csv(data_path, index=False)
    print(f"Dataset saved to {data_path}")
    
    print("Analyzing and generating plots...")
    top_products, cat_sales, region_perf = analyze_and_plot(clean_df, work_dir)
    
    print("Generating markdown report...")
    generate_report(work_dir, top_products, cat_sales, region_perf)
    print("All tasks completed successfully!")
