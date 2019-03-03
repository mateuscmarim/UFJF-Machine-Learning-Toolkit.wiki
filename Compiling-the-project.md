# Linux

In order to compile the project you need to have the following dependencies installed:
* gnuplot >= 5
* g++ >= 4.9.4 (Support to C++14)
* cmake (optional, only if use the method 2)

### Method 1:

After the requirements above are satisfied you just need to run the following command in the terminal:
```shell
g++ -std=c++14 <mainFileName>.cpp src/* -o example
```
Or the bellow, if the main file is inside the src folder:
```shell
g++ -std=c++14 src/* -o example
```
### Method 2 (cmake required):

First you need to enter in the ```cmake-build-debug``` folder, then you just type ```make``` in the terminal.

### Method 3 (CLion):
The project is entirely prepared to be used as a CLion project, so you just need to open it in the IDE options and run the build option with your main file.7
*Obs: You need to reload the cmake project in order to build the project.

### Method 4 (CodeBlocks):
Add the project files in codeblocks, set the compiler to support the C++14 in the build options and the project is ready to be built.

# Windows

### Method 1:
It's analogue to the Linux first method, but in the windows prompt command.

### Method 2 (CodeBlocks):
It's analogue to the Linux fourth method.

### Method 3 (CLion):
It's analogue to the Linux third method.