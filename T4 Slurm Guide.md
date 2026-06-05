# T4 Station SLURM Scheduler Guide

## IP address

The server has a private IP, it can be accessed with university VPN.  
IP PRIVATE ADDRESS: 10.20.30.43  
In order to use SLURM, you need an account. You can use the deeplearning account sending your ssh public key to [ivan.serina@unibs.it](mailto:ivan.serina@unibs.it) with subject **“DeepLearning and Architectures server request**”and connecting with  
    ssh deeplearning@10.20.30.43  
then you can create a folder in the home directory using your name (please remove it when you have finished).

## Resources

There are 32 CPUs, 224 Gb ram and 2 nvidia T4 GPUs available

## Base commands

**sbatch** is used to submit a job script for later execution. The script will typically contain one or more srun commands to launch parallel tasks.  
**scancel** is used to cancel a pending or running job or job step. It can also be used to send an arbitrary signal to all processes associated with a running job or job step.  
**squeue** reports the state of jobs or job steps. It has a wide variety of filtering, sorting, and formatting options. By default, it reports the running jobs in priority order and then the pending jobs in priority order.  
**srun** is used to submit a job for execution or initiate job steps in real time. srun has a wide variety of options to specify resource requirements, including: minimum and maximum node count, processor count, specific nodes to use or not use, and specific node characteristics (so much memory, disk space, certain required features, etc.). A job can contain multiple job steps executing sequentially or in parallel on independent or shared resources within the job's node allocation.

Other commands can be found [HERE](https://slurm.schedmd.com/quickstart.html#:~:text=The%20user%20commands%20include%3A%20sacct,run%20anywhere%20in%20the%20cluster.).

## SLURM Script and Options

To run a job with slurm you have to create a script, where you can specify the options you need. The complete list of options can be found [HERE](https://slurm.schedmd.com/sbatch.html).  
Here is a simple example for file test.job:  
\#\!/bin/bash  
\#SBATCH \-N 1      \# nodes requested(there’s just 1\)  
\#SBATCH \--job-name=test \# name of the job  
\#SBATCH \--output=/home/”username”/log\_out.out \#out log  
\#SBATCH \--error=/home/”username”/log\_error.err \#error log  
\#SBATCH \--time=20:00 \#execution time in minutes:seconds  
\#SBATCH \--mem=96000 \#requested memory  
\#SBATCH \--qos=normal \#Quality of service  
\#SBATCH \--gres=gpu:1 \#number of GPU requested  
\#SBATCH \--partition=batch \#Partition, determines the type of queue

\# Activate Anaconda work Environment  
source /home/${USER}/.bashrc

\# List of visible CUDA devices (GPUs)

\# Run python script  
python /home/deeplearning/test/prova\_gpu.py 

Other examples can be found [HERE](https://help.rc.ufl.edu/doc/Sample_SLURM_Scripts).

## GPUs Profiles

There is currently a partition with 2 GPUS  T4  (with 16 Gb).  
You can require generic GPUs, they are assigned randomly to you, up to 2\.   
\#SBATCH \--gres=gpu:1

## Partition profiles

With the option –partition it’s possible to specify the partition, that modifies the execution time limit of the job execution time **in minutes**. These are the profiles (they will be updated):

* PartitionName=**verylong** Nodes=ALL Default=NO MaxTime=UNLIMITED State=UP  
* PartitionName=**long** Nodes=ALL Default=NO MaxTime=20160 State=UP  
* PartitionName=**batch** Nodes=ALL Default=NO MaxTime=2880 State=UP  
* PartitionName=**debug** Nodes=ALL Default=YES MaxTime=30 State=UP

\#SBATCH \--partition=batch

For the partitions **long** and **verylong**, please use no more than 1 gpu.  
Currently, debug is the default partition.

## RUN the job

You can now run the job using:  
$  cd test  
$  sbatch test.job  
Yon can control the status of your job and the  queue using:  
$ squeue

