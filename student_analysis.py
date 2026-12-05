# # 📊 Student Performance Analysis
# ### Maincrafts Technology — Data Science/Analysis with Python Internship | Task 1
# 
# **Objective:** Explore the *Student Performance* dataset (`student-mat.csv`) and follow the standard data science workflow:
# 
# **Load → Clean → Analyze → Visualize → Conclude**
# 
# **Questions answered in this notebook:**
# 1. What is the average final grade (G3)?
# 2. How many students scored above 15?
# 3. Is study time correlated with performance?
# 4. Which gender performs better on average?
# 
# **Tools used:** Pandas, NumPy, Matplotlib, Seaborn

# ## 1. Import Libraries
# We import the libraries needed for data handling (**pandas**, **numpy**) and visualization (**matplotlib**, **seaborn**).

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# ## 2. Load the Dataset
# We use `pd.read_csv()` to read `student-mat.csv`.
# 
# > **Note:** The original UCI file uses a **semicolon (`;`)** as separator, while some copies use a comma. The code below detects the separator automatically, so it works with both versions.
# 
# *(If you are using Google Colab, upload `student-mat.csv` from the Files panel on the left, or run the optional upload cell below.)*

# Optional (Google Colab only): uncomment the two lines below to upload the file
# from google.colab import files
# uploaded = files.upload()

df = pd.read_csv("student-mat.csv", sep=None, engine="python")   # auto-detects ';' or ','
df.columns = df.columns.str.strip().str.replace('"', '')

print("Dataset loaded successfully!")
df.head()

# ## 3. Explore & Clean the Data
# ### 3.1 Shape and Data Types
# `df.shape` tells us the number of rows (students) and columns (features). `df.dtypes` / `df.info()` show the type of each column.

print("Shape of dataset (rows, columns):", df.shape)
print()
df.info()

# Count of columns by data type
df.dtypes.value_counts()

# ### 3.2 Check Missing Values
# We use `.isnull().sum()` to count missing values in every column.

missing = df.isnull().sum()
print("Total missing values in dataset:", missing.sum())
missing[missing > 0] if missing.sum() > 0 else print("✅ No missing values found in any column.")

# ### 3.3 Remove Duplicates
# Duplicate rows can bias the analysis, so we check for them and drop any that exist.

dup_count = df.duplicated().sum()
print("Duplicate rows found:", dup_count)

df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

# ### 3.4 Make Sure Grade Columns Are Numeric
# The grade columns **G1, G2, G3** (scale 0–20) and **studytime** must be numeric for analysis.

for col in ["G1", "G2", "G3", "studytime"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop any row where the final grade could not be read
df = df.dropna(subset=["G3"])
print("Clean dataset shape:", df.shape)
df[["G1", "G2", "G3", "studytime"]].describe()

# **Key columns used in this analysis:**
# 
# | Column | Meaning |
# |---|---|
# | `sex` | Student's gender (F = female, M = male) |
# | `studytime` | Weekly study time (1: <2 hrs, 2: 2–5 hrs, 3: 5–10 hrs, 4: >10 hrs) |
# | `G1`, `G2` | First and second period grades (0–20) |
# | `G3` | **Final grade** (0–20) — our main target |
# 
# ✅ The dataset is now **clean**: no missing values, no duplicates, and correct data types.

# ## 4. Analysis Questions
# ### Q1. What is the average final grade (G3)?

avg_g3 = df["G3"].mean()
print(f"Average Final Grade (G3): {avg_g3:.2f} out of 20")
print(f"Median Final Grade (G3):  {df['G3'].median():.1f}")
print(f"Std. deviation:           {df['G3'].std():.2f}")

# ### Q2. How many students scored above 15?

above_15 = (df["G3"] > 15).sum()
pct_above_15 = above_15 / len(df) * 100
print(f"Students with G3 > 15: {above_15} out of {len(df)} ({pct_above_15:.1f}%)")

# ### Q3. Is study time correlated with performance?
# We calculate the **Pearson correlation coefficient** between `studytime` and `G3` using NumPy.
# - Value close to **+1** → strong positive relationship
# - Value close to **0** → little or no relationship
# - Value close to **−1** → strong negative relationship

corr = np.corrcoef(df["studytime"], df["G3"])[0, 1]
print(f"Correlation between study time and final grade: {corr:.3f}")

if abs(corr) < 0.1:
    strength = "very weak (almost no)"
elif abs(corr) < 0.3:
    strength = "weak"
elif abs(corr) < 0.5:
    strength = "moderate"
else:
    strength = "strong"
direction = "positive" if corr > 0 else "negative"
print(f"Interpretation: {strength} {direction} correlation.")

# Average final grade for each study-time level
studytime_labels = {1: "<2 hrs", 2: "2-5 hrs", 3: "5-10 hrs", 4: ">10 hrs"}
st = df.groupby("studytime")["G3"].agg(["mean", "count"]).round(2)
st.index = st.index.map(studytime_labels)
st.columns = ["Average G3", "No. of students"]
st

# ### Q4. Which gender performs better on average?

gender_avg = df.groupby("sex")["G3"].mean().round(2)
gender_avg.index = gender_avg.index.map({"F": "Female", "M": "Male"})
print(gender_avg)
print()
better = gender_avg.idxmax()
diff = gender_avg.max() - gender_avg.min()
print(f"{better} students perform better on average, by {diff:.2f} points.")

# ## 5. Visualizations
# ### 5.1 Histogram of Final Grades
# Shows how the final grades (G3) are distributed across all students.

plt.hist(df["G3"], bins=10, color="skyblue", edgecolor="black")
plt.axvline(avg_g3, color="red", linestyle="--", label=f"Mean = {avg_g3:.2f}")
plt.title("Distribution of Final Grades (G3)")
plt.xlabel("Final Grade (0-20)")
plt.ylabel("Number of Students")
plt.legend()
plt.show()

# **Observation:** Most students score in the middle range (around 8–15). There is also a noticeable group of students with a grade of **0**, which most likely represents students who did not take/complete the final exam.

# ### 5.2 Scatterplot: Study Time vs Grades
# Since `studytime` only has 4 values, we add a small random *jitter* so overlapping points are visible, and draw a trend line.

jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(df))
plt.scatter(df["studytime"] + jitter, df["G3"], alpha=0.5, color="teal", edgecolor="white")

# Trend line
m, b = np.polyfit(df["studytime"], df["G3"], 1)
x = np.array([1, 4])
plt.plot(x, m * x + b, color="red", linewidth=2, label=f"Trend line (r = {corr:.2f})")

plt.xticks([1, 2, 3, 4], ["<2 hrs", "2-5 hrs", "5-10 hrs", ">10 hrs"])
plt.title("Study Time vs Final Grade")
plt.xlabel("Weekly Study Time")
plt.ylabel("Final Grade (G3)")
plt.legend()
plt.show()

# **Observation:** The trend line rises only slightly. Students who study more tend to score a little higher, but grades vary widely at every study-time level — study time alone does not strongly predict the final grade.

# ### 5.3 Bar Chart: Male vs Female Average Score

ax = sns.barplot(x=gender_avg.index, y=gender_avg.values, hue=gender_avg.index,
                 palette=["#f4a6c1", "#7fb3e0"], legend=False)
for i, v in enumerate(gender_avg.values):
    ax.text(i, v + 0.2, f"{v:.2f}", ha="center", fontweight="bold")
plt.title("Average Final Grade by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Final Grade (G3)")
plt.ylim(0, 20)
plt.show()

# **Observation:** The two bars are close; male students have a slightly higher average final grade than female students in this dataset.

# ### 5.4 (Bonus) Correlation Heatmap of Numeric Features
# A quick look at which numeric features are most related to the final grade.

numeric_df = df.select_dtypes(include="number")
plt.figure(figsize=(12, 9))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Heatmap of Numeric Features")
plt.show()

print("Top features correlated with G3:")
print(numeric_df.corr()["G3"].drop("G3").sort_values(key=abs, ascending=False).head(6).round(3))

# **Observation:** G1 and G2 (earlier period grades) are by far the strongest predictors of G3. Past `failures` has a clear negative relationship with the final grade.

# ## 6. Conclusion
# The cell below prints a summary of all findings computed from the data.

print("=" * 55)
print("          SUMMARY OF FINDINGS")
print("=" * 55)
print(f"1. Average final grade (G3):        {avg_g3:.2f} / 20")
print(f"2. Students scoring above 15:       {above_15} ({pct_above_15:.1f}%)")
print(f"3. Study time vs G3 correlation:    {corr:.3f} ({strength} {direction})")
print(f"4. Better average by gender:        {better} (by {diff:.2f} points)")
print("=" * 55)

# ### Key Takeaways
# - **Data quality:** The dataset was clean — no missing values and no duplicate rows.
# - **Average performance:** The average final grade is around the middle of the 0–20 scale, with most students between 8 and 15.
# - **High performers:** Only a small share of students scored above 15.
# - **Study time:** Study time has only a **weak positive** correlation with the final grade. Studying more helps a little, but other factors (earlier grades, past failures, etc.) matter much more.
# - **Gender:** Male students score slightly higher on average, but the difference is small.
# - **Best predictors:** Earlier grades **G1 and G2** are the strongest indicators of the final grade.
# 
# **Workflow followed:** Load ✅ → Clean ✅ → Analyze ✅ → Visualize ✅ → Conclude ✅
