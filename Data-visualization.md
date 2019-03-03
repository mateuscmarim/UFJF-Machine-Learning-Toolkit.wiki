# Visualizing Data

Data visualization is a useful tool for analyzing data before the processing to extract knowledge. Graphically visualizing data you can find a pattern in the relationship between the features, like if two or three features are enough to make the data linearly separable or if certain features are really relevant for the data. 

Here in this section, we'll see the tools provided by the framework to visualize the data in 2 and 3 dimensions.

First of all we'll need to add the correspondent includes:
```c++
#include "../includes/MLToolkit.hpp"
```
And now load the dataset in the data wrapper and initializing the visualization template:
```c++
Data<double> data("iris.data");
Visualization<double> plot(&data);
``` 

## Visualization without the separating hyperplane 

We have two options for plotting the data without the separating hyperplane, one in 2D:
```c++
plot.plot2D(1, 2);
```
Giving the following plot with the feature 1 in the x axis and the feature 2 in the y axis:

<p align="center">
<div style="text-align:center"><img src ="https://github.com/mateus558/Machine-Learning-Toolkit/blob/master/figs/iris2d-no-hyperplane.png?raw=true" /></div></p>

And in 3D:
```c++
plot.plot3D(1, 2, 3); 
```

with the features 1, 2 and 3 in the x, y and z axis respectively, giving the following 3D plot:

<p align="center">
<div style="text-align:center"><img src ="https://github.com/mateus558/Machine-Learning-Toolkit/blob/master/figs/iris3d-perceptron-no-hyperplane.png?raw=true" /></div></p>

## Visualization with the separating hyperplane

Before we plot the data, we need to train a classifier to show where the hyperplane separates the data. In this example, we'll choose the perceptron algorithm primal.

```c++
PerceptronPrimal<double> perceptron(std::make_shared<Data<double> >(data));
Solution sol;

perceptron.train();
sol = perceptron.getSolution();
```

Now that we have a solution, we can plot the graph, first in 2D:
```c++
plot.plot2DwithHyperplane(1, 2, sol);
```
with the following result:

<p align="center">
<div style="text-align:center"><img src ="https://github.com/mateus558/Machine-Learning-Toolkit/blob/master/figs/iris3d-perceptron-with-hyperplane.png.png?raw=true" /></div></p>

And in 3D:
```c++
plot.plot3DwithHyperplane(1, 2, 3, sol);
```
with the graph bellow:

<p align="center">
<div style="text-align:center"><img src ="https://github.com/mateus558/Machine-Learning-Toolkit/blob/master/figs/gnuplot_imap_iris.png?raw=true" /></div></p>
