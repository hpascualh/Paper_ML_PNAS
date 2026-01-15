import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import matplotlib.cm as cm
import random as rn
import scipy
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA,KernelPCA
import sklearn.preprocessing as skpre
from sklearn.preprocessing import MinMaxScaler
from scipy.signal import find_peaks


def _baseline_als(y, lam, p, niter=10):
    '''Asymmetric Least Squares Method'''
    L = len(y)
    D = sparse.csc_matrix(np.diff(np.eye(L), 2))
    w = np.ones(L)
    for i in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w*y)
        w = p * (y > z) + (1-p) * (y < z)
    return z

def correct_baseline(data, lam, p):
    corrected = np.zeros(data.shape)
    for i in range(data.shape[0]):
        baseline = _baseline_als(data[i,:],lam,p)
        corrected[i,:] = data[i,:] - baseline
    return corrected

def si_peak_norm(data, start):
    # data is a numpy array
    # for every sample ii, take the value of Si peak and normalize data w.r.t. that.
    x = np.zeros(data.shape)
    for ii in range(data.shape[0]):
        Si_peak_ii = np.max(data[ii,start:start+200]) # used for data starting at 200 cm-1
        x[ii,:] = data[ii,:] / Si_peak_ii
    return x
def scaling(data):
    scaler = MinMaxScaler().fit(data)
    data_transformed = scaler.transform(data)
    return data_transformed


def load_data(file_name, param2, smooth=True, baseline=True, scale=False, norm_si=None):
    ''' 
    Input: 
        path_to_file: 'path_to_file.xls'
        param2 = [['group1_sample0',..,'group_n_sample_0'],['group_1,sample_m',...,'group_n_sample_n']] 
        Optional: norm_si = specify the wavenumber to start the search of si peak. 
    Output:
        raman_shift: array of wavenumbers
        groups_dict: dict with arrays of data
'''
    df = pd.read_csv(file_name)
    df = df.replace(np.nan,0)
    
    raman_shift = df.loc[:,'Raman Shift'].to_numpy() # selecting Raman Shift variable
    
    # select data
    index_groups_dict = {}
    for c in range(len(param2)):
        for i in range(len(param2[0])):
            if c == 0:
                index_groups_dict["i"+str(i+1)] = param2[c][i]
            if c == 1:
                index_groups_dict['f'+str(i+1)] = param2[c][i]
    
    groups_dict = {}
    for i in range(len(param2[0])):
        groups_dict[i+1] = np.transpose(df.loc[:,index_groups_dict['i'+str(i+1)]:index_groups_dict['f'+str(i+1)]].to_numpy())
        if smooth:
            groups_dict[i+1] = savgol_filter(groups_dict[i+1], 11, 3)
        if baseline:
            groups_dict[i+1] = correct_baseline(groups_dict[i+1], 1e4, 1e-3)
        if scale:
            groups_dict[i+1] = scaling(groups_dict[i+1])
        if norm_si is not None:
            groups_dict[i+1] = si_peak_norm(groups_dict[i+1], norm_si)
        
    return raman_shift, groups_dict

def scale_minmax(data):
    scaler = MinMaxScaler().fit(data)
    X_new = scaler.fit_transform(data)
    return X_new
    
def plot_raman(x, data, title, s, data_labels, legend=False):
    plt.figure(figsize=s)
    n_samples = np.arange(0,data.shape[0],1)
    for n, lbl in zip(n_samples, data_labels): # data_labels is a list of strings. 
        plt.plot(x, data[n,:], linewidth=2, label=lbl); 
    plt.xlabel('Raman Shift (cm$^{-1}$)',fontsize=24); plt.ylabel('Intensity (A.U.)', fontsize=24)
    plt.tick_params(labelsize=20); plt.grid()
    if legend == True:
        plt.legend(fontsize='xx-large')
    plt.title(title,fontsize=24); plt.show()
    
def subplot_raman(xarray, data, data_labels, zoom_regions):
    # for 6 subplots
    # zoom_regions is a list of tuples s.t. [(a,b), (c,d), ...]
    n_subplots = len(zoom_regions) # n_subplots
    plt.figure(figsize=(20,10))
    for ii in range(n_subplots):
        plt.subplot(2,3,ii+1)
        x = xarray[zoom_regions[ii][0]:zoom_regions[ii][1]] # 600 - 800 cm-1
        y = data[:,zoom_regions[ii][0]:zoom_regions[ii][1]]
        n_samples = np.arange(0,data.shape[0],1)
        for n, lbl in zip(n_samples, data_labels): # data_labels is a list of strings. 
            plt.plot(x, y[n,:], label=lbl); 
        plt.xlabel('Raman Shift (cm-1)',fontsize=20); 
        if ii == 1 or 4:
            plt.ylabel('Relative Intensity', fontsize=20)
        plt.tick_params(labelsize=20); plt.grid()
        if len(data_labels) > 0:
            plt.legend(fontsize='x-large')
            
def _permute_dataset(data,target,seed=2):
    X = data.copy()
    feat_cols = [ 'pixel'+str(i) for i in range(X.shape[1]) ] # create list of headings for the dataframe columns
    df = pd.DataFrame(X,columns=feat_cols) # transform data from array to dataframe
    df['y'] = target # add a colum with the targets
    # For reproducability of the results
    np.random.seed(seed)
    rndperm = np.random.permutation(df.shape[0]) # create list of permutation indexes

    df_perm = df.loc[rndperm,:].copy() # permutate the data
    X_perm = df_perm[feat_cols].values # select the permutted data, without the permutted labels
    target_perm = df_perm['y'].values # select the permuted target labels, without the permutted data
    return X_perm, target_perm
    
def vis_2d(data,target,the_title, sp_names):
    X_perm, target_perm = _permute_dataset(data,target)
    pca2 = PCA(n_components=2).fit(X_perm)
    X_transf = pca2.transform(X_perm)
    
    plt.figure(figsize=(10,8))
    scatter = plt.scatter(X_transf[:,0], X_transf[:,1], c=target_perm, cmap=cm.brg, s=150)
    plt.xlabel('PC1 (q = %.4f)' %pca2.explained_variance_ratio_[0],fontsize=24) 
    plt.ylabel('PC2 (q = %.4f)' %pca2.explained_variance_ratio_[1], fontsize=24)
    plt.legend(handles=scatter.legend_elements()[0], 
           labels=sp_names,
           title="Samples")
    plt.title(the_title+str(' 2d'),fontsize=20); 
    plt.show()
    
    
def plot_PCs(x_array,X,the_title):
    pca = PCA().fit(X)
    x_transf = pca.transform(X)
    # Plot of PCs
    plt.figure(figsize=(10,8))
    plt.plot(x_array, pca.components_[0,:], label='PC1'); plt.plot(x_array, pca.components_[1,:], label='PC2'); 
    # plt.plot(x_array, pca.components_[2,:], label='PC3')
    plt.xlabel('Raman Shift',fontsize=24)
    plt.ylabel('Relative Intensity', fontsize=24)  # specify which!!
    plt.tick_params(labelsize=20)
    plt.grid()
    plt.legend(fontsize='xx-large')
    plt.title(the_title+str(' components'),fontsize=20)
    plt.show()
    
def create_dataset_2(data1, data2):
    # input: tuple with all the arrays
    X = np.concatenate((data1, data2), axis=0)
    y = np.concatenate((np.ones(data1.shape[0]), 2*np.ones(data2.shape[0])), axis=0)
    print('X dimensions: ', X.shape)
    print('y dimensions: ', y.shape)
    print('Untreated samples: ', data1.shape[0])
    print('ani-Treated samples 1: ', data2.shape[0])
    return X, y

def create_dataset_3(data1, data2, data3):
    # input: tuple with all the arrays
    X = np.concatenate((data1, data2, data3), axis=0)
    y = np.concatenate((np.ones(data1.shape[0]), 2*np.ones(data2.shape[0]), 3*np.ones(data3.shape[0])), axis=0)
    print('X dimensions: ', X.shape)
    print('y dimensions: ', y.shape)
    print('Untreated samples: ', data1.shape[0])
    print('ani-Treated samples 1: ', data2.shape[0])
    print('NMA-Treated samples 2: ', data3.shape[0])
    return X, y

def mean_var(data):
    x_mean = np.reshape(np.mean(data, 0), (1, data.shape[1]))
    x_var = np.reshape(np.var(data, 0), (1, data.shape[1]))
    return x_mean, x_var

def mean_std(data):
    x_mean = np.reshape(np.mean(data, 0), (1, data.shape[1]))
    x_std = np.reshape(np.std(data, 0), (1, data.shape[1]))
    return x_mean, x_std