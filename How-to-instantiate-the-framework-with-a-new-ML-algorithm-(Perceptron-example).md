There are many Machine Learning algorithms available and being researched, because of that, there's no library with all the implementations, sometimes those libraries that have the algorithm of interest don't satisfies the needs of the user or isn't well optimized, thinking in that the framework UFJF-MLTK provides a pattern to the developer or researcher expand the available collection of algorithms with their own implementations, also giving the opportunity to make their implementations available to other UFJF-MLTK users.

In this tutorial we will cover the basics steps to the user expand the framework by adding their own ML algorithms implementations with the given pattern. For that purpose the Perceptron[1] algorithm will be implemented as an example.

## Step 1: Instantiating the base class of the type of the ML algorithm being implemented

All the algorithms implemented in the framework are wrapped by a class to make the usage of the provided pattern and the advantages that are given by it, to use the pattern is needed to instantiate one of the available base classes that are made for a type of ML algorithm, the current available base classes are listed below:

* Classifier - For classification algorithms;
* PrimalClassifier - For classifiers in the primal formulation;
* DualClassifier - For classifiers in the dual formulation;
* FeatureSelection - For feature selection algorithms. 

For the perceptron example, as this is a classification algorithm and for simplicity we'll implement in it's primal formulation, a Perceptron class must be created inheriting the PrimalClassifier base class. As below:

```c++
#ifndef PERCEPTRON_H_INCLUDED
#define PERCEPTRON_H_INCLUDED

#include "../includes/Solution.hpp"
#include "../includes/Data.hpp"

template < typename T >
class Perceptron: public PrimalClassifier< T > {
 public:
     Perceptron(std::shared_ptr<Data< T > > samples): this->samples(samples) {}
     bool train() override;
     double evaluate(Point< T > p) override;
};

#endif
```
This is the skeleton of the algorithm, as can be seen, it uses the templates technology from C++, this is very useful when it's intended to make a generic algorithm that can use several types to represent the data, if it's used a good type to represent the data, the memory cost os the program is optimized, turning possible to use bigger datasets. 
If it's needed to specialize the algorithm for only a data type, then the alternative is the following:

```c++
template < >
class Perceptron<double> : public PrimalClassifier<double> {
    ...
};
```
Observe in our first piece of code that we have three functions already defined, the function `Perceptron();` that is the constructor of the class, the `bool train() override;` and `double evaluate(Point< T > p) override;` that fits a model in the given data and returns a rotule for the given point based on the trained model respectively. These functions are part of the proposed pattern and are obligated to be implemented by the base class.

As will be seen, the rest of the parameters needed by the perceptron are all provided by the base class, and no further declarations are needed in the header.

## Step 2: Implementing the algorithm

Now that the header was created, the implementation of the functions must be provided. Generally when templates are involved, both the defnitions and the implementations are made in the header, but when we need to make some bigger project the code become confuse and for better understanding and organization it's recommended to separete the implementation in the .cpp file, for this work we need to say to the compiler which data types we'll allow to the user use with the algorithm. 

For that, add the following lines at the end of the .cpp file with the allowed data types by the framework (If you specialized the template for only one type, this isn't needed):
```c++
template class Perceptron<int>;
template class Perceptron<double>;
template class Perceptron<float>;
template class Perceptron<int8_t>;
template class Perceptron<char>;
template class Perceptron<long long int>;
template class Perceptron<short int>;
template class Perceptron<long double>;
template class Perceptron<unsigned char>;
template class Perceptron<unsigned int>;
template class Perceptron<unsigned short int>;
```
It's also needed to include the headers needed:

```c++
#include "../includes/Perceptron.hpp"
````

As the constructor already have been implemented, we'll implement the overrided functions, starting by the train function, this tutorial it's not intended to give the theory behind the perceptron, so if you aren't familiar with it, read this [wikipedia article](https://en.wikipedia.org/wiki/Perceptron).

Below is the implementation of the algorithm with comments where it's needed:

```c++
template< typename T >
Perceptron< T >::train(){
    size_t i = 0, j = 0, k = 0, size = this->samples->getSize(), dim = this->samples->getDim(), error = 0;
    double bias = 0;
    std::vector<double> w(dim, 0.0), func(size, 0.0);

    //Limit the iterations of the algorithm to MAX_IT
    for(i = 0; i < this->MAX_IT; i++){
        error = 0;
        //Iterate through the data
        for(j = 0; j < size; j++){
            //Get a sample as input
            auto input = *this->samples[j];
            
            //Compute the function of the input
            for(func[j] = bias, k = 0; k < dim; k++){
                func[j] += (*input)[k] * w[k];
            }

            //Check if the input is a mistake
            if(input->y*func[j] <= 0.0){
                //Update the weights
                for(k = 0; k < dim; k++){
                    w[k] += this->rate * input->y * (*input)[k];
                }
                //Update the bias
                bias += this->rate * input->y;
                //Update the number of errors
                error++;
                //Increment the number of updates made
                this->ctot++;
            }
        }
        //Increment the number of steps through the data
        this->steps++;

        //If there's no errors, the algorithm reached the convergency
        if(error == 0){
            break;
        }
    }

    //Save the results
    this->solution.w = w;
    this->solution.bias = bias;
}
```

Note that none of the variables used with the keyword `this->` where declared in the Perceptron class, they are all defined in the base class `Classifier` and `PrimalClassifier`. For more information about them, access the [project page](https://mateus558.github.io/Machine-Learning-Toolkit/index.html).

Finally, we implement the evaluation function:

```c++
template < typename T >
double Perceptron< T >::evaluate(Point< T > p){
    double func = 0.0;
    size_t i, dim = this->solution.w.size();

    //Check if the dimension is correct
    if(p.x.size() != dim){
        cerr << "The point must have the same dimension of the feature set!" << endl;
        return 0;
    }

    //Compute the function
    for(func = this->solution.bias, i = 0; i < dim; i++){
        func += this->solution.w[i] * p[i];
    }

    //Return the rotule +1 or -1
    return (func >= 0)?1:-1;
}
```
After we have our wrapper for the perceptron algorithm we can use it as follow:

```c++
#include <iostream>
#include <memory>
#include "includes/Data.hpp"
#include "includes/Perceptron.hpp"

using namespace std;

int main(){
    size_t i;
    Data<double> data("iris.data");
    Perceptron<double> perc(std::make_shared<Data<double> >(data));
    Solution sol;

    perc.setMaxIterations(100);
    perc.setLearningRate(1.0);
    perc.train();

    sol = perc.getSolution();

    std::cout << "Weights: ";
    for(i = 0; i < data.getDim()-1; i++){
        std::cout << sol.w[i] << " ";
    }
    std::cout << sol.w[i] << "\n";
    std::cout << "bias: " << sol.bias << std::endl;
}
```

The resulting cpp file for the Perceptron is:

```c++
#include "../includes/Perceptron.hpp"

template< typename T >
Perceptron< T >::train(){
    size_t i = 0, j = 0, k = 0, size = this->samples->getSize(), dim = this->samples->getDim(), error = 0;
    double bias = 0;
    std::vector<double> w(dim, 0.0), func(size, 0.0);

    //Limit the iterations of the algorithm to MAX_IT
    for(i = 0; i < this->MAX_IT; i++){
        error = 0;
        //Iterate through the data
        for(j = 0; j < size; j++){
            //Get a sample as input
            auto input = *this->samples[j];
            
            //Compute the function of the input
            for(func[j] = bias, k = 0; k < dim; k++){
                func[j] += (*input)[k] * w[k];
            }

            //Check if the input is a mistake
            if(input->y*func[j] <= 0.0){
                //Update the weights
                for(k = 0; k < dim; k++){
                    w[k] += this->rate * input->y * (*input)[k];
                }
                //Update the bias
                bias += this->rate * input->y;
                //Update the number of errors
                error++;
                //Increment the number of updates made
                this->ctot++;
            }
        }
        //Increment the number of steps through the data
        this->steps++;

        //If there's no errors, the algorithm reached the convergency
        if(error == 0){
            break;
        }
    }

    //Save the results
    this->solution.w = w;
    this->solution.bias = bias;
}

template < typename T >
double PerceptronPrimal< T >::evaluate(Point< T > p){
    double func = 0.0;
    size_t i, dim = this->solution.w.size();

    //Check if the dimension is correct
    if(p.x.size() != dim){
        cerr << "The point must have the same dimension of the feature set!" << endl;
        return 0;
    }

    //Compute the function
    for(func = this->solution.bias, i = 0; i < dim; i++){
        func += this->solution.w[i] * p[i];
    }

    //Return the rotule +1 or -1
    return (func >= 0)?1:-1;
}

template class Perceptron<int>;
template class Perceptron<double>;
template class Perceptron<float>;
template class Perceptron<int8_t>;
template class Perceptron<char>;
template class Perceptron<long long int>;
template class Perceptron<short int>;
template class Perceptron<long double>;
template class Perceptron<unsigned char>;
template class Perceptron<unsigned int>;
template class Perceptron<unsigned short int>;
```
***


[1] ROSENBLATT, F. "The perceptron: a probabilistic model for information storage and organization in the brain", Psychological Review, v. 65, pp. 386-408, 1958.
