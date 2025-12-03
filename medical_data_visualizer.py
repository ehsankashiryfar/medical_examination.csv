import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# 1) Import data
df = pd.read_csv("medical_examination.csv")


# 2) Add 'overweight' column (BMI>25 → 1, else 0)
bmi = df["weight"] / (df["height"] / 100) ** 2
df["overweight"] = (bmi > 25).astype(int)

# 3) Normalize data: 0 = good, 1 = bad for cholesterol & gluc
df["cholesterol"] = (df["cholesterol"] > 1).astype(int)
df["gluc"] = (df["gluc"] > 1).astype(int)


def draw_cat_plot():
    # 4) Create DataFrame for cat plot using `pd.melt`
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=["cholesterol", "gluc", "smoke", "alco", "active", "overweight"],
    )

    # 5) Group and reformat data
    df_cat = (
        df_cat.groupby(["cardio", "variable", "value"])
        .size()
        .reset_index(name="total")
    )

    # 6) Draw the catplot
    g = sns.catplot(
        data=df_cat,
        x="variable",
        y="total",
        hue="value",
        col="cardio",
        kind="bar",
    )

    # 7) Get figure for output
    fig = g.fig

    # Do not modify these two lines
    fig.savefig("catplot.png")
    return fig


def draw_heat_map():
    # 8) Clean the data
    df_heat = df.copy()

    df_heat = df_heat[
        (df_heat["ap_lo"] <= df_heat["ap_hi"])
        & (df_heat["height"] >= df_heat["height"].quantile(0.025))
        & (df_heat["height"] <= df_heat["height"].quantile(0.975))
        & (df_heat["weight"] >= df_heat["weight"].quantile(0.025))
        & (df_heat["weight"] <= df_heat["weight"].quantile(0.975))
    ]

    # 9) Calculate the correlation matrix
    corr = df_heat.corr()

    # 10) Generate mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 11) Set up the matplotlib figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # 12) Draw the heatmap
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.5},
    )

    # Do not modify these two lines
    fig.savefig("heatmap.png")
    return fig
