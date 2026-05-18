import matplotlib.pyplot as plt
import seaborn as sns

def generate_visualizations(data):

    plt.figure(figsize=(8,5))

    sns.countplot(x="Churn", data=data)

    plt.title("Customer Churn Distribution")

    plt.savefig("../outputs/churn_plot.png")

    plt.close()