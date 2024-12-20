# Digital-Twin
A repository for the implementation of *"Graph Attention Network for Lane-wise and Topology-invariant Intersection Traffic Simulation"* paper.

In this work, we introduce a digital twin for intersection traffic flow based on Graph Neural Networks and Attention Mechanisms. These models provide a generic, fast, granular, and accurate alternative to commercial microsimulators for dynamic traffic flow modeling. They are sensitive to variations in primary traffic parameters without requiring adjustments to the topology and lane configuration of the target traffic intersection.

These digital twins are fully GPU-parallelized and can estimate lane-wise, fine-grained exit, and inflow waveform time series for over 1,000 intersections simultaneously in a matter of seconds. The model employs a graph attention neural network to estimate traffic waveforms for each lane and all directions at arbitrary traffic intersections. It is responsive to any (counter-)factual traffic input parameters, such as any combination of *signal timing plans*, *driver behaviors*, and *turning movement counts*, among others.


## Citations
-----
If you use Traffic Waveform Digital Twin in your research, please cite our preliminary work published in [arXiv](https://arxiv.org/abs/2404.07446).
Code release DOI: [![DOI](https://img.shields.io/badge/DOI-10.24433%2FCO.7952968.v1-blue)](https://doi.org/10.24433/CO.7952968.v1)


## Experiments
-----

# Exit-Digital-Twin
Architecture overview
![alt text](images/Exit-digitalTwin.png)
# Inflow-Digital-Twin
Architecture overview
![alt text](images/Inflow-digitalTwin.png)

you can run the Exit-Digital-Twin experiments with default settings using
``python run.py`` otherwise specifies your choice and run:

``python run.py --NET a --EXP b --DS c``

*NET* string value (a) is the architecture of the model shown as ["GATConv","SAGEConve","GCNConv"].
*EXP* string value (b) is the name of the experiment shown as ["EXIT","INFLOW"].
*DS* string value (c) is the choice of the dataset shown as ["REAL","RAND"].

The results of the experiments including plots, error values and trained models will be saved in ``results`` directory.


## Dataset
-----
Total number of 100 graph data samples from each Real-TMC and Random-TMC datasets are avaiable for Exit and Inflow waveforms estimation in ``data`` directory.


## Requirements
-----
* mlflow==2.7.1
* glob2
* jsonpickle==3.0.2
* lightning==2.0.9
* lxml==4.9.3
* matplotlib==3.8.0
* numpy==1.24.1
* pandas==2.1.1
* scikit-learn==1.3.0
* scipy==1.11.3
* torch-geometric==2.3.1
* torch==2.0.1
* torchvision==0.15.2



