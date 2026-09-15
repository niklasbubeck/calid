import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

class Plotter:
    def __init__(self, df, output_dir):
        self.df = df
        self.output_dir = output_dir
        
    def save_plot(self, fig, filename):
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close(fig)

    def plot_property_vs_metrics(self, property, metrics):
        fig, ax = plt.subplots(figsize=(12, 6))
        for metric in metrics:
            ax.plot(self.df[property], self.df[metric], marker='o', label=metric.upper())
        ax.set_xlabel(property.capitalize())
        ax.set_ylabel('Metric Value')
        ax.set_title(f'Effect of {property.capitalize()} on Metrics')
        ax.legend()
        ax.grid(True)
        self.save_plot(fig, f'{property}_vs_metrics.png')

    def plot_categorical_property(self, property, metrics):
        fig, ax = plt.subplots(figsize=(12, 6))
        df_melted = pd.melt(self.df, id_vars=[property], value_vars=metrics, var_name='Metric', value_name='Value')
        sns.boxplot(x=property, y='Value', hue='Metric', data=df_melted, ax=ax)
        ax.set_xlabel(property.capitalize())
        ax.set_ylabel('Metric Value')
        ax.set_title(f'Effect of {property.capitalize()} on Metrics')
        ax.legend(title='Metric')
        plt.xticks(rotation=45)
        self.save_plot(fig, f'{property}_vs_metrics.png')


    def create_all_plots(self, properties, metrics):
        for property in properties:
            if self.df[property].dtype == 'object':
                self.plot_categorical_property(property, metrics)
            else:
                self.plot_property_vs_metrics(property, metrics)
        

