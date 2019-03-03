## Data classification using Incremental Margin Algorithm Primal

In this tutorial, we'll run the classifier IMAp in the dataset Iris with the objective of learning the basic usage of the framework for training a model. <br />                                                                 

### Required Includes
These are the includes necessary:
```c++
#include "../includes/MLToolkit.hpp"
#include "../includes/IMA.hpp"
```


### Opening the dataset

First of all, we need to load a dataset into the memory, as said before we will be using the Iris dataset in this example. 
```c++
Data<double> data;

data.load("DB/iris.data");
```
If the file was succesfully open, we can get some info about the dataset, like the dimension of each sample, the size of the dataset, and other useful information.
```c++
std::cout << "Dataset information: " << std::endl;
std::cout << "Number of samples: " << data.getSize() << std::endl;
std::cout << "Samples dimension: " << data.getDim() << std::endl;
std::cout << "Negative points: " << data.getNumberNegativePoints () << std::endl;
std::cout << "Positive points: " << data.getNumberPositivePoints() << std::endl;
```

##  Setting and training the IMAp
Now that we loaded the dataset in the memory, we can set the algorithm parameters and train a model for the data. First we need to instantiate the class IMAp.

```c++
IMAp<double> imap(std::make_shared<Data>(data));
```

Remember to make the data object a _shared_ptr_, because it's a important part of the framework, it helps to share the memory between the objects and decreases the memory cost.

We can now run the algorithm with the default parameters, with no additional settings, but for the purpose of learning, let's set some parameters, like the p-norm, flexibilization, max_time that the perceptron algorithm can run and how close we want our solution from the optimal.

```c++
imap.setMaxTime(100);
imap.setpNorm(2);
imap.setFlexible(0);
imap.setAlphaAprox(1.0);
imap.setVerbose(0);
```
Training the model:

```c++
imap.train();
```

Now we can get the solution and show the results in the screen.
```c++
int i, dim = data.getDim();
Solution solution = imap.getSolution();

std::cout << "Weights: ";
for(i = 0; i < dim; i++){
    std::cout << solution.w[i] << " ";
}
std::cout << "\n Bias: " << solution.bias << std::endl;
```
### Visualizing the resulting hyperplane
With the trained model, we can use the Visualization module to see the hyperplane crossing the data in the chosen axis if the data has more than 3 dimensions.

```c++
Visualization<double> gnuplot(&data);

gnuplot.plot3DwithHyperplane(1, 2 ,3, solution);
``` 
Giving the following graph in gnuplot:

<p align="center">
<div style="text-align:center"><img src ="https://github.com/mateus558/Machine-Learning-Toolkit/blob/master/figs/gnuplot_imap_iris.png?raw=true" /></div></p>