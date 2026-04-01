#!/usr/bin/env python
# coding: utf-8

# In[1]:


import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')
import warnings
# !pip install scikit-plot
warnings.filterwarnings("ignore")


# In[3]:


proteomics_AP=pd.read_csv("Data/proteomics_AP.csv")
proteomics_PP=pd.read_csv("Data/proteomics_PP.csv")
proteomics_ML=pd.read_csv("Data/proteomics_ML.csv")
metabolomics_AP=pd.read_csv("Data/metabolomics_AP.csv")
metabolomics_PP=pd.read_csv("Data/metabolomics_PP.csv")
metabolomics_ML=pd.read_csv("Data/metabolomics_ML.csv")
lipidomics_AP=pd.read_csv("Data/lipidomics_AP.csv")
lipidomics_PP=pd.read_csv("Data/lipidomics_PP.csv")
lipidomics_ML=pd.read_csv("Data/lipidomics_ML.csv")


# In[4]:


cytof_AP=pd.read_csv("Data/cytof_AP.csv").rename(columns={"sampleID":"Subject ID"}).merge(lipidomics_AP[["Subject ID","Case/Control"]],on=["Subject ID"])
cytof_PP=pd.read_csv("Data/cytof_PP.csv").rename(columns={"sampleID":"Subject ID"}).merge(lipidomics_PP[["Subject ID","Case/Control"]],on=["Subject ID"])
cytof_ML=pd.read_csv("Data/cytof_ML.csv").rename(columns={"sampleID":"Subject ID"}).merge(lipidomics_ML[["Subject ID","Case/Control"]],on=["Subject ID"])


# In[5]:


multiomics_AP=proteomics_AP.merge(metabolomics_AP,on=["Subject ID","Case/Control"]).merge(lipidomics_AP,on=["Subject ID","Case/Control"]).merge(cytof_AP,on=["Subject ID","Case/Control"])
multiomics_PP=proteomics_PP.merge(metabolomics_PP,on=["Subject ID","Case/Control"]).merge(lipidomics_PP,on=["Subject ID","Case/Control"]).merge(cytof_PP,on=["Subject ID","Case/Control"])
multiomics_ML=proteomics_ML.merge(metabolomics_ML,on=["Subject ID","Case/Control"]).merge(lipidomics_ML,on=["Subject ID","Case/Control"]).merge(cytof_ML,on=["Subject ID","Case/Control"])


# In[6]:


#feature info
proteomics_info=pd.read_csv("Data/featuretable.csv")
metabolomics_info=pd.read_excel("Data/230509_EPOCH_all_Anno_metID_real_id_High_confidence.xlsx")


# In[3]:


#covariates
covariate_AP=pd.read_csv("Data/covariate_AP.csv")
covariate_PP=pd.read_csv("Data/covariate_PP.csv")
covariate_ML=pd.read_csv("Data/covariate_ML.csv")


# In[5]:


#metadata
AP_meta=pd.read_csv("Data/meta_AP.csv")
PP_meta=pd.read_csv("Data/meta_PP.csv")
ML_meta=pd.read_csv("Data/meta_ML.csv")


# ## PE effect

# ## Individual time point

# In[ ]:


def split(list_df,index):
    result=[]
    for i,omic in enumerate(list_df):
        result.append(omic.iloc[index].reset_index(drop=True))
    return result


# In[ ]:


def calculate_prevalence(y):
    """
    y:numpy array
    """
    if np.unique(y).shape[0]==2:
        uniques, counts = np.unique(y, return_counts=True)
        return dict(zip(uniques, counts / len(y)))[1]
    else:
        uniques, counts = np.unique(y, return_counts=True)
        return list(dict(zip(uniques, counts / len(y))).values())


# In[ ]:


def draw_p(y,result,o):
    p=mannwhitneyu(result[y.values==0],result[y.values==1],alternative="less")[1]
    #create df for boxplot
    boxplot_df = pd.DataFrame(result.reshape(-1,1), columns = ["Predict_Prob"])
    boxplot_df["True_Group"]=y.tolist()
    #generate box plot
    fig=plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111)
    sns.boxplot(data=boxplot_df, x="True_Group", y="Predict_Prob", order=None, hue_order=None)
    plt.ylim(0,1)
    if round(p,3)<0.001:
        plt.text(0.5, 0.9, f'P < 0.001',horizontalalignment='center',verticalalignment='top',transform=ax.transAxes,weight='bold')
    else:
        plt.text(0.5, 0.9, f'P = {round(p,3)}',horizontalalignment='center',verticalalignment='top',transform=ax.transAxes,weight='bold')
    plt.show()
    plt.close()
    return p
def draw_roc_bar(train_y,test_y,train_result,result,o):
    #plot parameters
    width=0.3
    #
    train_prevalence=calculate_prevalence(train_y)
    test_prevalence=calculate_prevalence(test_y)
    train_auc_score=roc_auc_score(train_y, train_result)
    test_auc_score=roc_auc_score(test_y, result)
    precision, recall, thresholds = precision_recall_curve(train_y, train_result)
    train_auprc_score = auc(recall, precision)
    precision, recall, thresholds = precision_recall_curve(test_y, result)
    test_auprc_score = auc(recall, precision)
    #roc curve
    plt.figure(figsize=(4,4))
    fpr, tpr, thresholds = roc_curve(test_y, result)
    plt.plot(fpr, tpr, label=f'AUC = {round(test_auc_score,3)}' )
    plt.plot([0, 1], [0, 1], linestyle='--',color="black")
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlabel('False positive rate',fontsize = 14)
    plt.ylabel('True positive rate',fontsize = 14)
    plt.legend(loc="lower right",fontsize=12)
    plt.show()
    plt.close()
    #roc bar
    plt.figure(figsize=(10,5))
    plt.subplot(121)
    plt.bar("AUROC", train_auc_score, width, label='AUROC')
    plt.text(0, train_auc_score, round(train_auc_score,3), ha = 'center',bbox = dict(facecolor = 'tab:blue', alpha =.5))
    plt.bar("AUPRC", train_auprc_score, width,label='AUPRC',color="tab:orange")
    plt.text(1, train_auprc_score, round(train_auprc_score,3), ha = 'center',bbox = dict(facecolor = "tab:orange", alpha =.5))
    plt.bar("AUPRC", train_prevalence, width,label='Prevalence',color="tab:green")
    plt.ylim(0,1)
    plt.title("Train Result")
    plt.legend(framealpha=0.5,loc='upper right')
    plt.subplot(122)
    plt.bar("AUROC", test_auc_score, width, label='AUROC')
    plt.text(0, test_auc_score, round(test_auc_score,3), ha = 'center',bbox = dict(facecolor = 'tab:blue', alpha =.5))
    plt.bar("AUPRC", test_auprc_score, width,label='AUPRC',color="tab:orange")
    plt.text(1, test_auprc_score, round(test_auprc_score,3), ha = 'center',bbox = dict(facecolor = "tab:orange", alpha =.5))
    plt.bar("AUPRC", test_prevalence, width,label='Prevalence',color="tab:green")
    plt.ylim(0,1)
    plt.title("Test Result")
    plt.legend(framealpha=0.5,loc='upper right')
    plt.show()
    plt.close()
    return test_auc_score,test_auprc_score,test_prevalence


# In[8]:


def ML_cla(ml_func,model_func,list_df,y_list,outcome_name=[],omics_name=[],params={},
              bootstrap_round=10,k=10,file_name=""):
    final_auc=[]
    final_auprc=[]
    final_prev=[]
    final_auprc_prev_ratio=[]
    final_p=[]
    final_test_mod_result=[]
    final_test_result=[]
    final_top_feature=[]
    for y in y_list:
        test_p_list,test_auc_score_list,test_auprc_score_list,test_prevalence_list,top_feature,top_f_score,test_mod_result,test_result=ml_func(model_func,list_df,y,params,omics_name,
                                  bootstrap_round,k,file_name)
        if len(list_df)==1:
            final_auc.append(test_auc_score_list[:-1])
            final_auprc.append(test_auprc_score_list[:-1])
            final_prev.append(test_prevalence_list[:-1])
            final_auprc_prev_ratio.append([x / y for x, y in zip(test_auprc_score_list, test_prevalence_list)][:-1])
            final_p.append(test_p_list[:-1])
            final_test_mod_result.append(test_mod_result)
            final_top_feature.append(top_feature)
        else:
            final_auc.append(test_auc_score_list)
            final_auprc.append(test_auprc_score_list)
            final_prev.append(test_prevalence_list)
            final_auprc_prev_ratio.append([x / y for x, y in zip(test_auprc_score_list, test_prevalence_list)])
            final_p.append(test_p_list)
            final_test_mod_result.append(test_mod_result)
            final_test_result.append(test_result)
            final_top_feature.append(top_feature)
    return final_test_mod_result,final_test_result,final_top_feature


# In[ ]:


from tqdm import tqdm
from xgboost import XGBRegressor,XGBClassifier
from sklearn.model_selection import train_test_split,LeaveOneOut,KFold,StratifiedKFold
from sklearn.base import is_classifier
from sklearn.model_selection import GridSearchCV
import shap
def st_cla(model_func,list_df,y,params={},omics_name=[],bootstrap_round=10,k=10,file_name=""):
    """ Do Kfold cross validation with the specified arguments
    model_func: function. Constructor of the model.
    list_df: list of df
    y: numpy.array
    """
    #generate top feature dict
    top_f={}
    top_f_score={}
    #result
    test_p_list=[]
    test_auc_score_list=[]
    test_auprc_score_list=[]
    test_prevalence_list=[]
    #generate result matrix
    #val result (will be final train result)
    train_mod_result=np.full((list_df[0].shape[0],bootstrap_round,k,len(omics_name)),np.nan)
    train_result=np.full((list_df[0].shape[0],bootstrap_round,k),np.nan)
    #test result
    test_mod_result=np.zeros((list_df[0].shape[0],bootstrap_round,len(omics_name)))
    test_result = np.zeros((list_df[0].shape[0],bootstrap_round))
    #shap value
    test_shap=[np.zeros((bootstrap_round,df.shape[0],df.shape[1])) for df in list_df]
    #set up train, test index for top features.
    train_index_dict={}
    test_index_dict={}
    # Built in K-fold function in Sci-Kit Learn
    
    np.random.seed(88)
    KFold_rs=np.random.randint(low=0,high=(2**32 - 1),size=bootstrap_round)
    np.random.seed(888)
    model_rs=np.random.randint(low=0,high=(2**32 - 1),size=(bootstrap_round,k))
    for rounds in tqdm(range(bootstrap_round),desc = 'Round'):
        skf = StratifiedKFold(n_splits=k,shuffle=True,random_state=KFold_rs[rounds])
        for (fold, (train_index, test_index)) in tqdm(enumerate(skf.split(list_df[0].values,y.values)),desc = 'fold'):
            train_X, test_X = split(list_df,train_index), split(list_df,test_index)
            train_y, test_y = y[train_index], y[test_index]
            train_index_dict[(rounds,fold)]=train_index
            test_index_dict[(rounds,fold)]=test_index
            #
            temp_model=[]
            #generate empty train,val result(use for meta learner in this fold)
            train_mod_prediction=None
            for i, omics in enumerate(omics_name):
                print(omics)
                train_X[i]=train_X[i].astype(float)
                #model,trainer set up | train, predict
                model=model_func(**params,random_state=model_rs[rounds,fold]).fit(train_X[i],train_y)
                # #record feature importance
                # xgb_fi[rounds,fold,i]=model.feature_importances_
                #record train result(for meta learner training)
                train_prediction=model.predict_proba(train_X[i])[:,1].reshape(-1,1)
                if i==0:
                    train_mod_prediction=train_prediction.copy()
                else:
                    train_mod_prediction=np.hstack((train_mod_prediction, train_prediction))
                #record val result(for final train result)
                for j, sample in enumerate(train_index):
                    train_mod_result[sample,rounds,fold,i]=train_prediction.reshape(-1)[j]
                #record trainer temporarily
                temp_model.append(model)
            #meta model,trainer set up | train, predict
            print("meta")
            if model_func.__name__=='XGBClassifier':
                clf = GridSearchCV(model_func(**params,random_state=model_rs[rounds,fold]),
                                   param_grid={"n_estimators":[10,30,50,70,100],
                                               "reg_alpha":[0,0.01,0.1,0.5],
                                               "reg_lambda":[0,0.01,0.1,0.5],
                                               "colsample_bytree":[0.5,0.7,0.9,1]},
                                   scoring="roc_auc",
                                  cv=10,
                                  verbose=1)
                clf.fit(train_mod_prediction,train_y)
                model=clf.best_estimator_
            else:
                model=model_func(**params,random_state=model_rs[rounds,fold]).fit(train_mod_prediction,train_y)
            #record val result(for meta learner validation)
            train_prediction=model.predict_proba(train_mod_prediction)[:,1]
            #record val result(for final train result)
            for j, sample in enumerate(train_index):
                train_result[sample,rounds,fold]=train_prediction.reshape(-1)[j]
            #
            temp_model.append(model)
            
            #generate test result
            test_mod_prediction=None
            for i, omics in enumerate(omics_name):
                test_X[i]=test_X[i].astype(float)
                test_prediction=temp_model[i].predict_proba(test_X[i])[:,1].reshape(-1,1)
                if i==0:
                    test_mod_prediction=test_prediction.copy()
                else:
                    test_mod_prediction=np.hstack((test_mod_prediction, test_prediction))
                #record SHAP value
                if is_classifier(temp_model[i]):
                    model_output="probability"
                else:
                    model_output="raw"
                if model_func.__name__=='XGBClassifier':
                    explainer=shap.TreeExplainer
                else:
                    explainer=shap.LinearExplainer
                # since the sample size is small, no need to further subsampling
                # np.random.seed(KFold_rs[rounds]+fold)
                # base_inds=np.random.choice(np.arange(train_X[0].shape[0]),size=100,replace=False)
                explainer = explainer(temp_model[i],train_X[i],feature_perturbation="interventional",model_output=model_output)
                shap_values = explainer.shap_values(test_X[i])
                for j, sample in enumerate(test_index):
                    test_shap[i][rounds,sample]=shap_values[j]
            for j, sample in enumerate(test_index):
                test_mod_result[sample,rounds]=test_mod_prediction[j]
            test_prediction=temp_model[-1].predict_proba(test_mod_prediction)[:,1]

            for j, sample in enumerate(test_index):
                test_result[sample,rounds]=test_prediction[j]
                
    #average result
    train_mod_result_=np.nansum(train_mod_result,axis=2)/(k-1) #average fold cv
    train_mod_result_=np.mean(train_mod_result_,axis=1)
    train_result_=np.nansum(train_result,axis=2)/(k-1) #average fold cv
    train_result_=np.mean(train_result_,axis=1)
    test_mod_result_=np.mean(test_mod_result,axis=1)
    test_result_=np.mean(test_result,axis=1)
    #To do: average feature importance
    #draw plot
    for i, omics in enumerate(omics_name):
        train_p=draw_p(y,train_mod_result_[:,i],omics)
        test_p=draw_p(y,test_mod_result_[:,i],omics)
        test_auc_score,test_auprc_score,test_prevalence=draw_roc_bar(y,y,train_mod_result_[:,i],test_mod_result_[:,i],omics)
        test_p_list.append(test_p)
        test_auc_score_list.append(test_auc_score)
        test_auprc_score_list.append(test_auprc_score)
        test_prevalence_list.append(test_prevalence)
    train_p=draw_p(y,train_result_,"meta")
    test_p=draw_p(y,test_result_,"meta")
    test_auc_score,test_auprc_score,test_prevalence=draw_roc_bar(y,y,train_result_,test_result_,"meta")
    test_p_list.append(test_p)
    test_auc_score_list.append(test_auc_score)
    test_auprc_score_list.append(test_auprc_score)
    test_prevalence_list.append(test_prevalence)
    if len(list_df)==1:
        test_p=test_p_list[0]
        test_auc_score=test_auc_score_list[0]
        test_auprc_score=test_auprc_score_list[0]
        test_prevalence=test_prevalence_list[0]
    else:
        test_p=test_p_list[-1]
        test_auc_score=test_auc_score_list[-1]
        test_auprc_score=test_auprc_score_list[-1]
        test_prevalence=test_prevalence_list[-1]
    if test_p<=0.05 and test_auc_score>0.5 and test_auprc_score > test_prevalence:
        for i in np.where((np.asarray(test_p_list[:-1])<=0.05) & 
                          (np.asarray(test_auc_score_list[:-1])>0.5) & 
                          (np.asarray(test_auprc_score_list[:-1]) > np.asarray(test_prevalence_list[:-1]))
                          )[0]:
            #generate corr, p for every round
            o_test_p=[]
            o_test_auroc=[]
            o_test_auprc=[]
            for rounds in range(bootstrap_round):
                p=mannwhitneyu(test_mod_result[:,rounds,i][y.values==0],test_mod_result[:,rounds,i][y.values==1],alternative="less")[1]
                o_test_p.append(p)
                o_test_auroc.append(roc_auc_score(y.values, test_mod_result[:,rounds,i]))
                precision, recall, thresholds = precision_recall_curve(y.values, test_mod_result[:,rounds,i])
                o_test_auprc.append(auc(recall, precision))
            top_feature(list_df[i],y,
                        test_shap[i],o_test_auroc,o_test_auprc,omics_name[i],params=params,
                        bootstrap_round=bootstrap_round,k=k, train_index_dict=train_index_dict,
                        test_index_dict=test_index_dict,file_name=file_name)
    for i in range(len(test_shap)):
        pd.DataFrame(np.mean(test_shap[i],axis=0)).to_csv(f'{file_name}_{omics_name[i]}_shap.csv',index=False)
        #save test_result and original shap value
    final_result_temp_df=pd.DataFrame({'true_value': y,
                  "late_fusion":test_result_
                  })
    for i, omics in enumerate(omics_name):
        final_result_temp_df[f"{omics}"]=test_mod_result_[:,i]
    final_result_temp_df.to_csv(f'{file_name}_late_fusion_result.csv',index=False)
    return test_p_list,test_auc_score_list,test_auprc_score_list,test_prevalence_list,top_f,top_f_score,test_mod_result_,test_result_


# In[ ]:


#Feature attribution analysis
def top_feature(df,y,test_shap,test_auroc,test_auprc,
                omic,params={},upperlimit=200,bootstrap_round=10,k=10,
                train_index_dict={},test_index_dict={},file_name=""):
    #set up p value
    top_feature_dict={}
    
    upperlimit=min(upperlimit,df.shape[1])
    
    # Built in K-fold function in Sci-Kit Learn
    for rounds in tqdm(range(bootstrap_round),desc = 'Round'):
        auroc=np.random.random(upperlimit)
        auprc=np.random.random(upperlimit)
        p=np.random.random(upperlimit)
        test_result = np.random.random((upperlimit,df.shape[0]))
        feature_name=df.columns[np.argsort(np.abs(test_shap[rounds]).mean(0))].tolist()
        for fold in tqdm(range(k),desc = 'fold'):
            train_index,test_index=train_index_dict[(rounds,fold)],test_index_dict[(rounds,fold)]
            train_X, test_X = df.iloc[train_index], df.iloc[test_index]
            train_y, test_y = y[train_index], y[test_index]
            if (set(np.unique(train_y)).issubset({0, 1})) and (set(np.unique(test_y)).issubset({0, 1})):
                model_func=XGBClassifier
            else:
                model_func=XGBRegressor
            for i in range(upperlimit):
                #model,trainer set up | train, predict[feature_name[-1:-(1+i+1):-1]]
                model=model_func(**params).fit(train_X[feature_name[-1:-(1+i+1):-1]].values,train_y)
                #record train result(for meta learner training)
                if is_classifier(model_func):
                    test_prediction=model.predict_proba(test_X[feature_name[-1:-(1+i+1):-1]].values)[:,1]
                else:
                    test_prediction=model.predict(test_X[feature_name[-1:-(1+i+1):-1]].values)
                for j, sample in enumerate(test_index):
                    test_result[i,sample]=test_prediction[j]
        for i in range(upperlimit):
            p_=mannwhitneyu(test_result[i].reshape(-1)[y.values==0],test_result[i].reshape(-1)[y.values==1],alternative="less")[1]
            auroc_=roc_auc_score(y.values, test_result[i].reshape(-1))
            precision, recall, thresholds = precision_recall_curve(y.values, test_result[i].reshape(-1))
            auprc_=auc(recall, precision)
            if (p_<=0.05) and (auroc_>test_auroc[rounds]) and (auprc_>test_auprc[rounds]):
                top_feature_dict[rounds]=feature_name[-1:-(1+i+1):-1]
                break
            else:
                auroc[i]=auroc_
                auprc[i]=auprc_
                p[i]=p_
                if i == (upperlimit-1):
                    top_feature_dict[rounds]=np.hstack((auroc.reshape(-1,1), auprc.reshape(-1,1),p.reshape(-1,1)))
    with pd.ExcelWriter(f"FAA_{file_name}_{omic}.xlsx") as writer:
        for i in top_feature_dict.keys():
            pd.DataFrame(top_feature_dict[i]).to_excel(writer, sheet_name=f"round{i}", index=False)


# In[9]:


#AP
omics_name=["Proteomics",
            "Metabolomics",
            "Lipidomics",
            "Cytof"
           ]
outcome_list=["PE"]
list_df=[multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
        ]
y_list=[multiomics_AP["Case/Control"].replace({"Case":1,"Control":0})]
AP_test_mod_result,AP_test_result,AP_top_f=ML_cla(st_cla,XGBClassifier,list_df,y_list,outcome_list,omics_name,params={},
              bootstrap_round=10,k=10,file_name="PE_AP")


# In[ ]:


#PP
omics_name=["Proteomics",
            "Metabolomics",
            "Lipidomics",
            "Cytof"
           ]
outcome_list=["PE"]
list_df=[multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
        ]
y_list=[multiomics_PP["Case/Control"].replace({"Case":1,"Control":0})]
PP_test_mod_result,PP_test_result,PP_top_f=ML_cla(st_cla,XGBClassifier,list_df,y_list,outcome_list,omics_name,params={},
              bootstrap_round=10,k=10,file_name="PE_PP")


# In[ ]:


#ML
omics_name=["Proteomics",
            "Metabolomics",
            "Lipidomics",
            "Cytof"
           ]
outcome_list=["PE"]
list_df=[multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
        ]
y_list=[multiomics_ML["Case/Control"].replace({"Case":1,"Control":0})]
ML_test_mod_result,ML_test_result,ML_top_f=ML_cla(st_cla,XGBClassifier,list_df,y_list,outcome_list,omics_name,params={},
              bootstrap_round=10,k=10,file_name="PE_ML")


# ## Longitudinal validation

# In[ ]:


def ML_cla_val_APPP(ml_func,model_func,train_list_df,train_y_list,test_list_df,test_y_list,train_subject_id,test_subject_id,
               outcome_name=[],omics_name=[],params={},
              bootstrap_round=10,k=10,file_name="",):

    final_auc=[]
    final_auprc=[]
    final_prev=[]
    final_auprc_prev_ratio=[]
    final_p=[]
    final_test_mod_result=[]
    final_test_result=[]
    final_top_feature=[]
    for train_y,test_y in zip(train_y_list,test_y_list):
        test_p_list,test_auc_score_list,test_auprc_score_list,test_prevalence_list,top_feature,top_f_score,\
        test_mod_result,test_result=ml_func(model_func,train_list_df,train_y,test_list_df,test_y,
                                            train_subject_id,test_subject_id,params,omics_name,
                                  bootstrap_round,k,file_name)
        if len(train_list_df)==1:
            final_auc.append(test_auc_score_list[:-1])
            final_auprc.append(test_auprc_score_list[:-1])
            final_prev.append(test_prevalence_list[:-1])
            final_auprc_prev_ratio.append([x / y for x, y in zip(test_auprc_score_list, test_prevalence_list)][:-1])
            final_p.append(test_p_list[:-1])
            final_test_mod_result.append(test_mod_result)
            final_top_feature.append(top_feature)
        else:
            final_auc.append(test_auc_score_list)
            final_auprc.append(test_auprc_score_list)
            final_prev.append(test_prevalence_list)
            final_auprc_prev_ratio.append([x / y for x, y in zip(test_auprc_score_list, test_prevalence_list)])
            final_p.append(test_p_list)
            final_test_mod_result.append(test_mod_result)
            final_test_result.append(test_result)
            final_top_feature.append(top_feature)
    return final_test_mod_result,final_test_result,final_top_feature


# In[ ]:


def st_cla_val_APPP(model_func,train_list_df,train_y,test_list_df,test_y,train_subject_id,test_subject_id,params={},omics_name=[],bootstrap_round=10,k=10,file_name=""):
    """ Do Kfold cross validation with the specified arguments
    model_func: function. 
        Constructor of the model.
    list_df: list of df
    y: numpy.array
    """
    #generate top feature dict
    top_f={}
    top_f_score={}
    #result
    test_p_list=[]
    test_auc_score_list=[]
    test_auprc_score_list=[]
    test_prevalence_list=[]
    #generate result matrix
    #val result (will be final train result)
    train_mod_result=np.full((train_list_df[0].shape[0],bootstrap_round,k,len(omics_name)),np.nan)
    train_result=np.full((train_list_df[0].shape[0],bootstrap_round,k),np.nan)
    #test result
    test_mod_result=np.full((test_list_df[0].shape[0],bootstrap_round,k,len(omics_name)),np.nan)
    test_result = np.full((test_list_df[0].shape[0],bootstrap_round,k),np.nan)
    #shap value
    test_shap=[np.full((bootstrap_round,k,df.shape[0],df.shape[1]),np.nan) for df in test_list_df]

    np.random.seed(88)
    KFold_rs=np.random.randint(low=0,high=(2**32 - 1),size=bootstrap_round)
    np.random.seed(888)
    model_rs=np.random.randint(low=0,high=(2**32 - 1),size=(bootstrap_round,k))
    for rounds in tqdm(range(bootstrap_round),desc = 'Round'):
        kf = KFold(n_splits=k,shuffle=True,random_state=KFold_rs[rounds])
        for (fold, (train_index, test_index)) in tqdm(enumerate(kf.split(train_list_df[0].values)),desc = 'fold'):
            test_index=np.asarray([i for i, elem in enumerate(test_subject_id) if elem not in train_subject_id[train_index]])
            train_X, test_X = split(train_list_df,train_index), split(test_list_df,test_index)
            train_y_, test_y_ = train_y[train_index], test_y[test_index]
            #
            temp_model=[]
            #generate empty train,val result(use for meta learner in this fold)
            train_mod_prediction=None
            for i, omics in enumerate(omics_name):
                print(omics)
                train_X[i]=train_X[i].astype(float)
                #model,trainer set up | train, predict
                model=model_func(**params,random_state=model_rs[rounds,fold]).fit(train_X[i],train_y_)
                #record train result(for meta learner training)
                train_prediction=model.predict_proba(train_X[i])[:,1].reshape(-1,1)
                if i==0:
                    train_mod_prediction=train_prediction.copy()
                else:
                    train_mod_prediction=np.hstack((train_mod_prediction, train_prediction))
                #record val result(for final train result)
                for j, sample in enumerate(train_index):
                    train_mod_result[sample,rounds,fold,i]=train_prediction.reshape(-1)[j]
                #record trainer temporarily
                temp_model.append(model)
            #meta model,trainer set up | train, predict
            print("meta")
            if model_func.__name__=='XGBClassifier':
                clf = GridSearchCV(model_func(**params,random_state=model_rs[rounds,fold]),
                                   param_grid={"n_estimators":[10,30,50,70,100],
                                               "reg_alpha":[0,0.01,0.1,0.5],
                                               "reg_lambda":[0,0.01,0.1,0.5],
                                               "colsample_bytree":[0.5,0.7,0.9,1]},
                                   scoring="roc_auc",
                                  cv=10,
                                  verbose=1)
                clf.fit(train_mod_prediction,train_y_)
                model=clf.best_estimator_
            else:
                model=model_func(**params,random_state=model_rs[rounds,fold]).fit(train_mod_prediction,train_y_)
            #record val result(for meta learner validation)
            train_prediction=model.predict_proba(train_mod_prediction)[:,1]
            #record val result(for final train result)
            for j, sample in enumerate(train_index):
                train_result[sample,rounds,fold]=train_prediction.reshape(-1)[j]
            #
            temp_model.append(model)
            
            #generate test result
            test_mod_prediction=None
            for i, omics in enumerate(omics_name):
                test_X[i]=test_X[i].astype(float)
                test_prediction=temp_model[i].predict_proba(test_X[i])[:,1].reshape(-1,1)
                if i==0:
                    test_mod_prediction=test_prediction.copy()
                else:
                    test_mod_prediction=np.hstack((test_mod_prediction, test_prediction))
                #record SHAP value
                if is_classifier(temp_model[i]):
                    model_output="probability"
                else:
                    model_output="raw"
                # since the sample size is small, no need to further subsampling
                # np.random.seed(KFold_rs[rounds]+fold)
                # base_inds=np.random.choice(np.arange(train_X[0].shape[0]),size=100,replace=False)
                explainer = shap.TreeExplainer(temp_model[i],train_X[i],feature_perturbation="interventional",model_output=model_output)
                shap_values = explainer.shap_values(test_X[i])
                for j, sample in enumerate(test_index):
                    test_shap[i][rounds,fold,sample]=shap_values[j]
            for j, sample in enumerate(test_index):
                test_mod_result[sample,rounds,fold]=test_mod_prediction[j]
            test_prediction=temp_model[-1].predict_proba(test_mod_prediction)[:,1]

            for j, sample in enumerate(test_index):
                test_result[sample,rounds,fold]=test_prediction.reshape(-1)[j]
                
    #average result
    train_mod_result=np.nanmean(train_mod_result,axis=2) #average fold cv
    train_mod_result=np.mean(train_mod_result,axis=1)
    train_result=np.nanmean(train_result,axis=2) #average fold cv
    train_result=np.mean(train_result,axis=1)
    test_mod_result=np.nanmean(test_mod_result,axis=2) #average fold cv
    test_mod_result=np.mean(test_mod_result,axis=1)
    test_result=np.nanmean(test_result,axis=2) #average fold cv
    test_result=np.mean(test_result,axis=1)
    #average feature importance
    for i in range(len(test_shap)):
        test_shap[i]=np.nanmean(test_shap[i],axis=1)
        test_shap[i]=np.mean(test_shap[i],axis=0)
    #To do: average feature importance
    test_list_df_=test_list_df.copy()
    #draw plot
    for i, omics in enumerate(omics_name):
        test_list_df_[i]=test_list_df_[i].astype(float)
        train_p=draw_p(train_y,train_mod_result[:,i],omics)
        test_p=draw_p(test_y,test_mod_result[:,i],omics)
        test_auc_score,test_auprc_score,test_prevalence=draw_roc_bar(train_y,test_y,train_mod_result[:,i],test_mod_result[:,i],omics)
        test_p_list.append(test_p)
        test_auc_score_list.append(test_auc_score)
        test_auprc_score_list.append(test_auprc_score)
        test_prevalence_list.append(test_prevalence)
        shap.summary_plot(test_shap[i], test_list_df_[i], plot_type="bar",max_display=10)
        shap.summary_plot(test_shap[i],test_list_df_[i],max_display=10)
        if test_p<=0.05 and test_auc_score>0.5 and test_auprc_score > test_prevalence:
            top_f[omics]=list(list_df[i].columns[np.argsort(np.abs(test_shap[i]).mean(0))])[-50:][::-1]
            top_f_score[omics]=np.abs(test_shap[i]).mean(0)[np.argsort(np.abs(test_shap[i]).mean(0))][-50:][::-1]
        else:
            top_f[omics]=[]
            top_f_score[omics]=np.empty((0))
    train_p=draw_p(train_y,train_result,"meta")
    test_p=draw_p(test_y,test_result,"meta")
    test_auc_score,test_auprc_score,test_prevalence=draw_roc_bar(train_y,test_y,train_result,test_result,"meta")
    test_p_list.append(test_p)
    test_auc_score_list.append(test_auc_score)
    test_auprc_score_list.append(test_auprc_score)
    test_prevalence_list.append(test_prevalence)
    final_result_temp_df=pd.DataFrame({'true_value': test_y,
                  "late_fusion":test_result
                  })
    for i, omics in enumerate(omics_name):
        final_result_temp_df[f"{omics}"]=test_mod_result[:,i]
    final_result_temp_df.to_csv(f'{file_name}_late_fusion_result.csv',index=False)
    return test_p_list,test_auc_score_list,test_auprc_score_list,test_prevalence_list,top_f,top_f_score,test_mod_result,test_result


# In[ ]:


def ML_cla_val(ml_func,model_func,train_list_df,train_y_list,test_list_df,test_y_list,
               outcome_name=[],omics_name=[],params={},
              bootstrap_round=10,k=10):

    final_auc=[]
    final_auprc=[]
    final_prev=[]
    final_auprc_prev_ratio=[]
    final_p=[]
    final_test_mod_result=[]
    final_test_result=[]
    final_top_feature=[]
    for train_y,test_y in zip(train_y_list,test_y_list):
        test_p_list,test_auc_score_list,test_auprc_score_list,test_prevalence_list,top_feature,top_f_score,test_mod_result,test_result=ml_func(model_func,train_list_df,train_y,test_list_df,test_y,params,omics_name,
                                  bootstrap_round,k)
        if len(train_list_df)==1:
            final_auc.append(test_auc_score_list[:-1])
            final_auprc.append(test_auprc_score_list[:-1])
            final_prev.append(test_prevalence_list[:-1])
            final_auprc_prev_ratio.append([x / y for x, y in zip(test_auprc_score_list, test_prevalence_list)][:-1])
            final_p.append(test_p_list[:-1])
            final_test_mod_result.append(test_mod_result)
            final_top_feature.append(top_feature)
        else:
            final_auc.append(test_auc_score_list)
            final_auprc.append(test_auprc_score_list)
            final_prev.append(test_prevalence_list)
            final_auprc_prev_ratio.append([x / y for x, y in zip(test_auprc_score_list, test_prevalence_list)])
            final_p.append(test_p_list)
            final_test_mod_result.append(test_mod_result)
            final_test_result.append(test_result)
            final_top_feature.append(top_feature)
    return final_test_mod_result,final_test_result,final_top_feature


# In[ ]:


def st_cla_val(model_func,train_list_df,train_y,test_list_df,test_y,params={},omics_name=[],bootstrap_round=10,k=10):
    """ Do Kfold cross validation with the specified arguments
    model_func: function. 
        Constructor of the model.
    list_df: list of df
    y: numpy.array
    """
    #generate top feature dict
    top_f={}
    top_f_score={}
    #result
    test_p_list=[]
    test_auc_score_list=[]
    test_auprc_score_list=[]
    test_prevalence_list=[]
    #shap value
    test_shap=[]

    # Built in K-fold function in Sci-Kit Learn
    temp_model=[]
    #generate empty train,val result(use for meta learner in this fold)
    train_mod_result=None
    for i, omics in enumerate(omics_name):
        print(omics)
        train_list_df[i]=train_list_df[i].astype(float)
        #model,trainer set up | train, predict
        model=model_func(**params,random_state=100).fit(train_list_df[i],train_y)
        #record train result(for meta learner training)
        train_prediction=model.predict_proba(train_list_df[i])[:,1].reshape(-1,1)
        if i==0:
            train_mod_result=train_prediction.copy()
        else:
            train_mod_result=np.hstack((train_mod_result, train_prediction))
        #record trainer temporarily
        temp_model.append(model)
    #meta model,trainer set up | train, predict
    print("meta")
    clf = GridSearchCV(model_func(**params,random_state=100),
       param_grid={"n_estimators":[10,30,50,70,100],
                   "reg_alpha":[0,0.01,0.1,0.5],
                   "reg_lambda":[0,0.01,0.1,0.5],
                   "colsample_bytree":[0.5,0.7,0.9,1]},
       scoring="roc_auc",
      cv=10,
      verbose=1)
    clf.fit(train_mod_result,train_y)
    model=clf.best_estimator_
    #record val result(for meta learner validation)
    train_result=model.predict_proba(train_mod_result)[:,1]
    #
    temp_model.append(model)

    #generate test result
    test_mod_result=None
    for i, omics in enumerate(omics_name):
        test_list_df[i]=test_list_df[i].astype(float)
        test_prediction=temp_model[i].predict_proba(test_list_df[i])[:,1].reshape(-1,1)
        if i==0:
            test_mod_result=test_prediction.copy()
        else:
            test_mod_result=np.hstack((test_mod_result, test_prediction))
        #record SHAP value
        if is_classifier(temp_model[i]):
            model_output="probability"
        else:
            model_output="raw"
        # since the sample size is small, no need to further subsampling
        # np.random.seed(KFold_rs[rounds]+fold)
        # base_inds=np.random.choice(np.arange(train_X[0].shape[0]),size=100,replace=False)
        explainer = shap.TreeExplainer(temp_model[i],train_list_df[i],feature_perturbation="interventional",model_output=model_output)
        shap_values = explainer.shap_values(test_list_df[i])
        test_shap.append(shap_values)
    test_result=temp_model[-1].predict_proba(test_mod_result)[:,1]
                
    #To do: average feature importance
    test_list_df_=test_list_df.copy()
    #draw plot
    for i, omics in enumerate(omics_name):
        test_list_df_[i]=test_list_df_[i].astype(float)
        train_p=draw_p(train_y,train_mod_result[:,i],omics)
        test_p=draw_p(test_y,test_mod_result[:,i],omics)
        test_auc_score,test_auprc_score,test_prevalence=draw_roc_bar(train_y,test_y,train_mod_result[:,i],test_mod_result[:,i],omics)
        test_p_list.append(test_p)
        test_auc_score_list.append(test_auc_score)
        test_auprc_score_list.append(test_auprc_score)
        test_prevalence_list.append(test_prevalence)
        shap.summary_plot(test_shap[i], test_list_df_[i], plot_type="bar",max_display=10)
        shap.summary_plot(test_shap[i],test_list_df_[i],max_display=10)
        if test_p<=0.05 and test_auc_score>0.5 and test_auprc_score > test_prevalence:
            top_f[omics]=list(test_list_df[i].columns[np.argsort(np.abs(test_shap[i]).mean(0))])[-50:][::-1]
            top_f_score[omics]=np.abs(test_shap[i]).mean(0)[np.argsort(np.abs(test_shap[i]).mean(0))][-50:][::-1]
        else:
            top_f[omics]=[]
            top_f_score[omics]=np.empty((0))
    train_p=draw_p(train_y,train_result,"meta")
    test_p=draw_p(test_y,test_result,"meta")
    test_auc_score,test_auprc_score,test_prevalence=draw_roc_bar(train_y,test_y,train_result,test_result,"meta")
    test_p_list.append(test_p)
    test_auc_score_list.append(test_auc_score)
    test_auprc_score_list.append(test_auprc_score)
    test_prevalence_list.append(test_prevalence)
    
    return test_p_list,test_auc_score_list,test_auprc_score_list,test_prevalence_list,top_f,top_f_score,test_mod_result,test_result


# In[18]:


#AP -> PP
omics_name=["Proteomics",
            "Metabolomics",
            "Lipidomics",
            "Cytof"
           ]
outcome_list=["PE"]
train_list_df=[multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
               multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
              ]
test_list_df=[multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
              multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
              ]
train_y_list=[multiomics_AP["Case/Control"].replace({"Case":1,"Control":0})]
test_y_list=[multiomics_PP["Case/Control"].replace({"Case":1,"Control":0})]
APPP_test_mod_result,APPP_test_result,APPP_top_f=ML_cla_val_APPP(st_cla_val_APPP,XGBClassifier,
                                                 train_list_df,train_y_list,
                                                 test_list_df,test_y_list,multiomics_AP["Subject ID"].values,
                                                                 multiomics_PP["Subject ID"].values,
                                                 outcome_list,omics_name
                                                 ,params={},bootstrap_round=10,k=10,file_name="PE_AP_PP")  


# In[103]:


#AP -> ML
omics_name=["Proteomics",
            "Metabolomics",
            "Lipidomics",
            "Cytof"
           ]
outcome_list=["PE"]
train_list_df=[multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
               multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
              ]
test_list_df=[multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
              multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
              ]
train_y_list=[multiomics_AP["Case/Control"].replace({"Case":1,"Control":0})]
test_y_list=[multiomics_ML["Case/Control"].replace({"Case":1,"Control":0})]
APML_test_mod_result,APML_test_result,APML_top_f=ML_cla_val(st_cla_val,XGBClassifier,
                                                 train_list_df,train_y_list,
                                                 test_list_df,test_y_list,
                                                 outcome_list,omics_name
                                                 ,params={})  


# In[104]:


#pp -> ML
omics_name=["Proteomics",
            "Metabolomics",
            "Lipidomics",
            "Cytof"
           ]
outcome_list=["PE"]
train_list_df=[multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
               multiomics_PP.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
              ]
test_list_df=[multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,:7289],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289:7289+1985],
         multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985:7289+1985+735],
              multiomics_ML.drop(["Subject ID","Case/Control"],axis=1).iloc[:,7289+1985+735:7289+1985+735+2191]
              ]
train_y_list=[multiomics_PP["Case/Control"].replace({"Case":1,"Control":0})]
test_y_list=[multiomics_ML["Case/Control"].replace({"Case":1,"Control":0})]
PPML_test_mod_result,PPML_test_result,PPML_top_f=ML_cla_val(st_cla_val,XGBClassifier,
                                                 train_list_df,train_y_list,
                                                 test_list_df,test_y_list,
                                                 outcome_list,omics_name
                                                 ,params={})  


# In[420]:


PE_AP_result=pd.read_csv("PE_AP_late_fusion_result.csv")
PE_PP_result=pd.read_csv("PE_PP_late_fusion_result.csv")
PE_ML_result=pd.read_csv("PE_ML_late_fusion_result.csv")
PE_AP_result.rename(columns={"late_fusion":"Late fusion"},inplace=True)
PE_PP_result.rename(columns={"late_fusion":"Late fusion"},inplace=True)
PE_ML_result.rename(columns={"late_fusion":"Late fusion"},inplace=True)


# In[374]:


palette="colorblind6"
color=sns.color_palette(palette, 4)
color.append('#52414c')
plt.figure(figsize=(4,4))
for i, mod in enumerate(['Proteomics','Metabolomics','Lipidomics','Cytof','Late fusion']):
    fpr, tpr, thresholds = roc_curve(PE_AP_result.true_value.values, PE_AP_result[mod].values)
    plt.plot(fpr, tpr, label=f'{mod}(AUC = {round(roc_auc_score(PE_AP_result.true_value.values, PE_AP_result[mod].values),3)})' ,color=color[i])
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_AP_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[375]:


palette="colorblind6"
color=sns.color_palette(palette, 4)
color.append('#7c90a0')
plt.figure(figsize=(4,4))
for i, mod in enumerate(['Proteomics','Metabolomics','Lipidomics','Cytof','Late fusion']):
    fpr, tpr, thresholds = roc_curve(PE_PP_result.true_value.values, PE_PP_result[mod].values)
    plt.plot(fpr, tpr, label=f'{mod}(AUC = {round(roc_auc_score(PE_PP_result.true_value.values, PE_PP_result[mod].values),3)})' ,color=color[i])
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_PP_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[102]:


palette="colorblind6"
color=sns.color_palette(palette, 4)
color.append('#b5aa9d')
plt.figure(figsize=(4,4))
for i, mod in enumerate(['Proteomics','Metabolomics','Lipidomics','Cytof','Late fusion']):
    fpr, tpr, thresholds = roc_curve(PE_ML_result.true_value.values, PE_ML_result[mod].values)
    plt.plot(fpr, tpr, label=f'{mod}(AUC = {round(roc_auc_score(PE_ML_result.true_value.values, PE_ML_result[mod].values),3)})' ,color=color[i])
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_ML_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[23]:


plt.figure(figsize=(4,4))
fpr, tpr, thresholds = roc_curve(PE_AP_result.true_value.values, PE_AP_result.late_fusion.values)
plt.plot(fpr, tpr, label=f'AP(AUC = {round(roc_auc_score(PE_AP_result.true_value.values, PE_AP_result.late_fusion.values),3)})' ,color='#52414c')
fpr, tpr, thresholds = roc_curve(PE_PP_result.true_value.values, PE_PP_result.late_fusion.values)
plt.plot(fpr, tpr, label=f'PP(AUC = {round(roc_auc_score(PE_PP_result.true_value.values, PE_PP_result.late_fusion.values),3)})' ,color='#7c90a0')
fpr, tpr, thresholds = roc_curve(PE_ML_result.true_value.values, PE_ML_result.late_fusion.values)
plt.plot(fpr, tpr, label=f'ML(AUC = {round(roc_auc_score(PE_ML_result.true_value.values, PE_ML_result.late_fusion.values),3)})' ,color='#b5aa9d')
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[459]:


plt.figure(figsize=(4,4))
for i, mod in enumerate(['Proteomics','Metabolomics','Lipidomics','Cytof']):
    fpr, tpr, thresholds = roc_curve(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, APML_test_mod_result[0][:,i])
    plt.plot(fpr, tpr, label=f'{mod}(AUC = {round(roc_auc_score(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, APML_test_mod_result[0][:,i]),3)})' ,color=color[i])
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_APML_model_omics_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[460]:


plt.figure(figsize=(4,4))
for i, mod in enumerate(['Proteomics','Metabolomics','Lipidomics','Cytof']):
    fpr, tpr, thresholds = roc_curve(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_test_mod_result[0][:,i])
    plt.plot(fpr, tpr, label=f'{mod}(AUC = {round(roc_auc_score(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_test_mod_result[0][:,i]),3)})' ,color=color[i])
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_PPML_model_omics_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[105]:


plt.figure(figsize=(4,4))
# fpr, tpr, thresholds = roc_curve(multiomics_PP["Case/Control"].replace({"Case":1,"Control":0}).values, APPP_test_result[0])
# plt.plot(fpr, tpr, label=f'AP->PP(AUC = {round(roc_auc_score(multiomics_PP["Case/Control"].replace({"Case":1,"Control":0}).values, APPP_test_result[0]),3)})' ,color='#fe4a49')
fpr, tpr, thresholds = roc_curve(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, APML_test_result[0])
plt.plot(fpr, tpr, label=f'AP->ML(AUC = {round(roc_auc_score(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, APML_test_result[0]),3)})' ,color='#fed766')
# fpr, tpr, thresholds = roc_curve(multiomics_AP["Case/Control"].replace({"Case":1,"Control":0}).values, PPAP_test_result[0])
# plt.plot(fpr, tpr, label=f'PP->AP(AUC = {round(roc_auc_score(multiomics_AP["Case/Control"].replace({"Case":1,"Control":0}).values, PPAP_test_result[0]),3)})' ,color='#009fb7')
fpr, tpr, thresholds = roc_curve(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_test_result[0])
plt.plot(fpr, tpr, label=f'PP->ML(AUC = {round(roc_auc_score(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_test_result[0]),3)})' ,color='#009fb7')##604d53
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_longitudinal_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[145]:


plt.figure(figsize=(4,4))
fpr, tpr, thresholds = roc_curve(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, APML_test_result[0])
plt.plot(fpr, tpr, label=f'AP->ML(AUC = {round(roc_auc_score(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, APML_test_result[0]),3)})' ,color='#fed766')
fpr, tpr, thresholds = roc_curve(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_test_result[0])
plt.plot(fpr, tpr, label=f'PP->ML(AUC = {round(roc_auc_score(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_test_result[0]),3)})' ,color='#009fb7')##604d53
fpr, tpr, thresholds = roc_curve(PE_ML_result.true_value.values, PE_ML_result.late_fusion.values)
plt.plot(fpr, tpr, label=f'ML(AUC = {round(roc_auc_score(PE_ML_result.true_value.values, PE_ML_result.late_fusion.values),3)})' ,color='#b5aa9d')
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right") 
plt.tight_layout()
plt.savefig(f'PE_ML_model_comparison.png',format="png",dpi=300)
plt.show()
plt.close()


# # model prediction score and top feature value and covariates

# In[135]:


PE_AP_result["Subject ID"]=multiomics_AP["Subject ID"]
PE_PP_result["Subject ID"]=multiomics_PP["Subject ID"]
PE_ML_result["Subject ID"]=multiomics_ML["Subject ID"]


# In[136]:


PE_AP_result=PE_AP_result.merge(covariate_AP[['Subject ID',"Case/Control",'BMI @ Sampling','GDM','GA or Time since last Delivery']],on='Subject ID')
PE_PP_result=PE_PP_result.merge(covariate_PP[['Subject ID',"Case/Control",'BMI @ Sampling','GDM','GA or Time since last Delivery']],on='Subject ID')
PE_ML_result=PE_ML_result.merge(covariate_ML[['Subject ID',"Case/Control",'BMI @ Sampling','GDM','GA or Time since last Delivery']],on='Subject ID')


# In[283]:


plt.figure(figsize=(4,4))
sns.scatterplot(data=PE_AP_result,x="GA or Time since last Delivery",y="Late fusion",
                hue="Case/Control",hue_order=["Control","Case"])
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_AP_result[PE_AP_result["Case/Control"]=="Case"]["GA or Time since last Delivery"].values,
                                                  PE_AP_result[PE_AP_result["Case/Control"]=="Case"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:orange')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:orange', alpha=0.2,edgecolor="None")
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_AP_result[PE_AP_result["Case/Control"]=="Control"]["GA or Time since last Delivery"].values,
                                                  PE_AP_result[PE_AP_result["Case/Control"]=="Control"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:blue')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:blue', alpha=0.2,edgecolor="None")
plt.ylim([-0.1, 1.1])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Gestational Age (wks)",fontsize = 14)
plt.ylabel("Prediction Score",fontsize = 14)
plt.legend( loc="lower right")
plt.tight_layout()
plt.savefig(f'PE_AP_model_score_along_time.png',format="png",dpi=300)
plt.show()
plt.close()


# In[282]:


plt.figure(figsize=(4,4))
sns.scatterplot(data=PE_PP_result,x="GA or Time since last Delivery",y="Late fusion",
                hue="Case/Control",hue_order=["Control","Case"])
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_PP_result[PE_PP_result["Case/Control"]=="Case"]["GA or Time since last Delivery"].values,
                                                  PE_PP_result[PE_PP_result["Case/Control"]=="Case"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:orange')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:orange', alpha=0.2,edgecolor="None")
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_PP_result[PE_PP_result["Case/Control"]=="Control"]["GA or Time since last Delivery"].values,
                                                  PE_PP_result[PE_PP_result["Case/Control"]=="Control"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:blue')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:blue', alpha=0.2,edgecolor="None")
plt.ylim([-0.1, 1.1])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Time after Delivery (wks)",fontsize = 14)
plt.ylabel("Prediction Score",fontsize = 14)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f'PE_PP_model_score_along_time.png',format="png",dpi=300)
plt.show()
plt.close()


# In[151]:


plt.figure(figsize=(4,4))
sns.scatterplot(data=PE_ML_result,x="GA or Time since last Delivery",y="Late fusion",
                hue="Case/Control",hue_order=["Control","Case"])
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_ML_result[PE_ML_result["Case/Control"]=="Case"]["GA or Time since last Delivery"].values,
                                                  PE_ML_result[PE_ML_result["Case/Control"]=="Case"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:orange')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:orange', alpha=0.2,edgecolor="None")
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_ML_result[PE_ML_result["Case/Control"]=="Control"]["GA or Time since last Delivery"].values,
                                                  PE_ML_result[PE_ML_result["Case/Control"]=="Control"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:blue')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:blue', alpha=0.2,edgecolor="None")
plt.ylim([-0.1, 1.1])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Time after Delivery (wks)",fontsize = 14)
plt.ylabel("Prediction Score",fontsize = 14)
plt.legend( loc="lower right")
plt.show()
plt.close()


# In[163]:


PE_APML_result=pd.DataFrame(APML_test_result[0],columns=["Late fusion"])
PE_APML_result["Subject ID"]=multiomics_ML["Subject ID"]
PE_PPML_result=pd.DataFrame(PPML_test_result[0],columns=["Late fusion"])
PE_PPML_result["Subject ID"]=multiomics_ML["Subject ID"]


# In[164]:


PE_APML_result=PE_APML_result.merge(covariate_ML[['Subject ID',"Case/Control",'BMI @ Sampling','GDM','GA or Time since last Delivery']],on='Subject ID')
PE_PPML_result=PE_PPML_result.merge(covariate_ML[['Subject ID',"Case/Control",'BMI @ Sampling','GDM','GA or Time since last Delivery']],on='Subject ID')


# In[281]:


plt.figure(figsize=(4,4))
sns.scatterplot(data=PE_APML_result,x="GA or Time since last Delivery",y="Late fusion",
                hue="Case/Control",hue_order=["Control","Case"])
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_APML_result[PE_APML_result["Case/Control"]=="Case"]["GA or Time since last Delivery"].values,
                                                  PE_APML_result[PE_APML_result["Case/Control"]=="Case"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:orange')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:orange', alpha=0.2,edgecolor="None")
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_APML_result[PE_APML_result["Case/Control"]=="Control"]["GA or Time since last Delivery"].values,
                                                  PE_APML_result[PE_APML_result["Case/Control"]=="Control"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:blue')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:blue', alpha=0.2,edgecolor="None")
plt.ylim([-0.1, 1.1])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Time after Delivery (wks)",fontsize = 14)
plt.ylabel("Prediction Score",fontsize = 14)
plt.legend( loc="lower right")
plt.tight_layout()
plt.savefig(f'PE_APML_model_score_along_time.png',format="png",dpi=300)
plt.show()
plt.close()


# In[280]:


plt.figure(figsize=(4,4))
sns.scatterplot(data=PE_PPML_result,x="GA or Time since last Delivery",y="Late fusion",
                hue="Case/Control",hue_order=["Control","Case"])
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_PPML_result[PE_PPML_result["Case/Control"]=="Case"]["GA or Time since last Delivery"].values,
                                                  PE_PPML_result[PE_PPML_result["Case/Control"]=="Case"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:orange')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:orange', alpha=0.2,edgecolor="None")
xnew, ynew,y_lowerbound, y_upperbound=generate_ci(PE_PPML_result[PE_PPML_result["Case/Control"]=="Control"]["GA or Time since last Delivery"].values,
                                                  PE_PPML_result[PE_PPML_result["Case/Control"]=="Control"]["Late fusion"].values,epsilon=5)
plt.plot(xnew, ynew, color='tab:blue')
plt.fill_between(xnew, y_lowerbound, y_upperbound, color='tab:blue', alpha=0.2,edgecolor="None")
plt.ylim([-0.1, 1.1])
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Time after Delivery (wks)",fontsize = 14)
plt.ylabel("Prediction Score",fontsize = 14)
plt.legend( loc="lower right")
plt.tight_layout()
plt.savefig(f'PE_PPML_model_score_along_time.png',format="png",dpi=300)
plt.show()
plt.close()


# # covariate adjustment

# In[217]:


# Create DataFrame
AP_covariate_df = pd.DataFrame({
    "Subject ID":multiomics_AP["Subject ID"],
    'true_label': multiomics_AP["Case/Control"].replace({"Case":1,"Control":0}).values,
    "predicted_prob":PE_AP_result["Late fusion"]
})
PP_covariate_df = pd.DataFrame({
    "Subject ID":multiomics_PP["Subject ID"],
    'true_label': multiomics_PP["Case/Control"].replace({"Case":1,"Control":0}).values,
    "predicted_prob":PE_PP_result["Late fusion"]
})
PPML_covariate_df = pd.DataFrame({
    "Subject ID":multiomics_ML["Subject ID"],
    'true_label': multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values,
    "predicted_prob":PPML_test_result[0]
})


# In[218]:


AP_covariate_df=AP_covariate_df.merge(confounder_AP,on="Subject ID")
PP_covariate_df=PP_covariate_df.merge(confounder_PP,on="Subject ID")
PPML_covariate_df=PPML_covariate_df.merge(confounder_ML,on="Subject ID")


# In[230]:


import statsmodels.api as sm
from scipy.stats import pointbiserialr
import pingouin as pg
def covariate_adjustment(covariate_df):
    pcor_df=pd.DataFrame()
    #without adjustment
    # point biserial correlation
    r,p=pointbiserialr(covariate_df['true_label'].values,covariate_df['predicted_prob'].values)
    # bootstrap for confidence interval
    r_bootstrap=np.random.random(10000)
    np.random.seed(99)
    for i in range(10000):
        indices = np.random.choice(covariate_df['true_label'].values.shape[0], covariate_df['true_label'].values.shape[0], replace=True)
        x_bootstrap = covariate_df['predicted_prob'].values[indices]
        y_bootstrap = covariate_df['true_label'].values[indices]
        r_bootstrap[i]=pointbiserialr(y_bootstrap,x_bootstrap)[0]
    pcor_result=pd.DataFrame({"r":r,
                             "CI95%":[[np.quantile(r_bootstrap, 0.025),np.quantile(r_bootstrap, 0.975)]],
                             "p-val":p,
                             "Covariate":"Without Adjustment"
                            })
    pcor_df=pd.concat([pcor_df,pcor_result])
    test_df=covariate_df[covariate_df["BMI measurement categories 0=at the study visit; 1=at a clinic visit the same day as the study visit; 2=at a clinic visit within 3 weeks of the study visit; or 3=at a clinic visit more than 3 weeks from the study visit"]<3]
    model_x = sm.OLS(test_df['predicted_prob'], sm.add_constant(test_df["BMI @ Sampling"]))
    model_y = sm.OLS(test_df['true_label'], sm.add_constant(test_df["BMI @ Sampling"]))
    results_x = model_x.fit()
    results_y = model_y.fit()
    # Calculate residuals
    residuals_x = results_x.resid.values
    residuals_y = results_y.resid.values
    # point biserial correlation
    r,p=spearmanr(residuals_y,residuals_x)
    # bootstrap for confidence interval
    r_bootstrap=np.random.random(10000)
    np.random.seed(99)
    for i in range(10000):
        indices = np.random.choice(residuals_x.shape[0], residuals_x.shape[0], replace=True)
        x_bootstrap = residuals_x[indices]
        y_bootstrap = residuals_y[indices]
        r_bootstrap[i]=spearmanr(x_bootstrap,y_bootstrap)[0]
    pcor_result=pd.DataFrame({"r":r,
                         "CI95%":[[np.quantile(r_bootstrap, 0.025),np.quantile(r_bootstrap, 0.975)]],
                         "p-val":p,
                         "Covariate":"BMI @ Sampling"
                        })
    pcor_df=pd.concat([pcor_df,pcor_result])
    #
    model_x = sm.OLS(covariate_df['predicted_prob'], sm.add_constant(covariate_df["GDM"]))
    model_y = sm.OLS(covariate_df['true_label'], sm.add_constant(covariate_df["GDM"]))
    results_x = model_x.fit()
    results_y = model_y.fit()
    # Calculate residuals
    residuals_x = results_x.resid.values
    residuals_y = results_y.resid.values
    # point biserial correlation
    r,p=spearmanr(residuals_y,residuals_x)
    # bootstrap for confidence interval
    r_bootstrap=np.random.random(10000)
    np.random.seed(99)
    for i in range(10000):
        indices = np.random.choice(residuals_x.shape[0], residuals_x.shape[0], replace=True)
        x_bootstrap = residuals_x[indices]
        y_bootstrap = residuals_y[indices]
        r_bootstrap[i]=spearmanr(x_bootstrap,y_bootstrap)[0]
    pcor_result=pd.DataFrame({"r":r,
                         "CI95%":[[np.quantile(r_bootstrap, 0.025),np.quantile(r_bootstrap, 0.975)]],
                         "p-val":p,
                         "Covariate":"GDM"
                        })
    pcor_df=pd.concat([pcor_df,pcor_result])
    # semi partial correlation from scratch
    model_x = sm.OLS(covariate_df['predicted_prob'], sm.add_constant(covariate_df["GA or Time since last Delivery"]))
    results_x = model_x.fit()
    # Calculate residuals
    residuals_x = results_x.resid.values
    # point biserial correlation
    r,p=pointbiserialr(covariate_df['true_label'].values,residuals_x)
    # bootstrap for confidence interval
    r_bootstrap=np.random.random(10000)
    np.random.seed(99)
    for i in range(10000):
        indices = np.random.choice(residuals_x.shape[0], residuals_x.shape[0], replace=True)
        x_bootstrap = residuals_x[indices]
        y_bootstrap = covariate_df['true_label'].values[indices]
        r_bootstrap[i]=pointbiserialr(y_bootstrap,x_bootstrap)[0]
    pcor_result=pd.DataFrame({"r":r,
                         "CI95%":[[np.quantile(r_bootstrap, 0.025),np.quantile(r_bootstrap, 0.975)]],
                         "p-val":p,
                         "Covariate":"GA or Time since last Delivery"
                        })
    pcor_df=pd.concat([pcor_df,pcor_result])
    return pcor_df


# In[231]:


AP_covariate_result=covariate_adjustment(AP_covariate_df)
PP_covariate_result=covariate_adjustment(PP_covariate_df)
PPML_covariate_result=covariate_adjustment(PPML_covariate_df)


# In[296]:


def draw_covariate_result(covariate_result,file_name):
    plt.figure(figsize=(4,4.7))
    for j,cov in enumerate(covariate_result["Covariate"].unique()):
        mean=covariate_result[(covariate_result["Covariate"]==cov)]["r"].values[0]
        upper=covariate_result[(covariate_result["Covariate"]==cov)]["CI95%"].values[0][1]
        lower=covariate_result[(covariate_result["Covariate"]==cov)]["CI95%"].values[0][0]
        pv=covariate_result[(covariate_result["Covariate"]==cov)]["p-val"].values[0]
        plt.plot([j, j], [upper, lower],color="k")
        plt.plot([j-0.1, j+0.1], [upper, upper],color="k")
        plt.plot([j-0.1, j+0.1], [lower, lower],color="k")
        plt.plot(j, mean, 'o', color="k",label=cov)
        if pv<=0.05 and pv>0.01:
            plt.text(j, upper+0.02, "*" , ha = 'center',c="r")
        elif pv<=0.01 and pv>0.001:
            plt.text(j, upper+0.02, "**" , ha = 'center',c="r")
        elif pv<=0.001 and pv>0.0001:
            plt.text(j, upper+0.02, "***" , ha = 'center',c="r")
        elif pv<=0.0001:
            plt.text(j, upper+0.02, "****" , ha = 'center',c="r")
    if file_name=="AP":
        time="GA"
    else:
        time="Time since\nlast delivery"
    plt.xticks(list(range(covariate_result["Covariate"].nunique())),
               ["Without\nAdjustment","BMI at\nSampling","GDM",time]
               ,fontsize=12,rotation=90)
    plt.yticks(fontsize=12)
    plt.xlabel('Covariate',fontsize = 14)
    plt.ylabel("Correlation coefficient",fontsize = 14)
    plt.ylim(0,1)
    # plt.legend(bbox_to_anchor=(1.04, 0.5), loc="center left")
    plt.tight_layout()
    plt.savefig(f'/home/chshu/Nima Lab/project/EPOCH/result/multiomics/graph/PE_{file_name}_model_covariate_adjustment.png',format="png",dpi=300)
    plt.show()
    plt.close()


# In[297]:


draw_covariate_result(AP_covariate_result,"AP")


# In[298]:


draw_covariate_result(PP_covariate_result,"PP")


# In[299]:


draw_covariate_result(PPML_covariate_result,"PPML")


# # correlation network of top features

# In[37]:


feature_name=multiomics_AP.drop(["Subject ID","Case/Control"],axis=1).columns.tolist()


# In[38]:


import math
def cohend(d1, d2):
    # calculate the size of samples
    n1, n2 = len(d1), len(d2)
    # calculate the variance of the samples
    s1, s2 = np.var(d1, ddof=1), np.var(d2, ddof=1)
    # calculate the pooled standard deviation
    s = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    # calculate the means of the samples
    u1, u2 = np.mean(d1), np.mean(d2)
    # calculate the effect size
    return (u1 - u2) / s


# In[39]:


PE_AP_cohend=np.full(len(feature_name),np.nan)
PE_AP_pv=np.full(len(feature_name),np.nan)
for i,feature in enumerate(feature_name):
    temp_df=multiomics_AP.dropna(subset=feature)
    if (temp_df[feature].nunique()==1):
        PE_AP_cohend[i]=0
        PE_AP_pv[i]=1
    else:
        PE_AP_cohend[i]=cohend(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)
        PE_AP_pv[i]=mannwhitneyu(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)[1]
reject,PE_AP_pvals_corrected,alphacSidak,alphacBonf = multipletests(PE_AP_pv, alpha=0.05, method='fdr_bh')


# In[40]:


PE_PP_cohend=np.full(len(feature_name),np.nan)
PE_PP_pv=np.full(len(feature_name),np.nan)
for i,feature in enumerate(feature_name):
    temp_df=multiomics_PP.dropna(subset=feature)
    if (temp_df[feature].nunique()==1):
        PE_PP_cohend[i]=0
        PE_PP_pv[i]=1
    else:
        PE_PP_cohend[i]=cohend(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)
        PE_PP_pv[i]=mannwhitneyu(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)[1]
reject,PE_PP_pvals_corrected,alphacSidak,alphacBonf = multipletests(PE_PP_pv, alpha=0.05, method='fdr_bh')


# In[41]:


PE_ML_cohend=np.full(len(feature_name),np.nan)
PE_ML_pv=np.full(len(feature_name),np.nan)
for i,feature in enumerate(feature_name):
    temp_df=multiomics_ML.dropna(subset=feature)
    if (temp_df[feature].nunique()==1):
        PE_ML_cohend[i]=0
        PE_ML_pv[i]=1
    else:
        PE_ML_cohend[i]=cohend(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)
        PE_ML_pv[i]=mannwhitneyu(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)[1]
reject,PE_ML_pvals_corrected,alphacSidak,alphacBonf = multipletests(PE_ML_pv, alpha=0.05, method='fdr_bh')


# In[42]:


univariate_result=pd.DataFrame({"feature":feature_name,
                                "AP_cohen":PE_AP_cohend,
                                "AP_pv":PE_AP_pvals_corrected,
                                "PP_cohen":PE_PP_cohend,
                                "PP_pv":PE_PP_pvals_corrected,
                                "ML_cohen":PE_ML_cohend,
                                "ML_pv":PE_ML_pvals_corrected,
                               })


# In[288]:


import matplotlib.colors as mcolors

def mix_multiple_colors(colors, weights=None):
    # Convert hex colors to RGB
    rgbs = np.array([mcolors.to_rgb(c) for c in colors])
    
    # Default to equal weights if none provided
    if weights is None:
        weights = np.ones(len(colors)) / len(colors)
    else:
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize weights
    
    # Weighted average of RGB
    mixed_rgb = np.average(rgbs, axis=0, weights=weights)
    
    # Convert back to hex
    return mcolors.to_hex(mixed_rgb)


# In[292]:


from matplotlib_venn import venn3, venn3_circles
plt.figure(figsize=(4,4))
v = venn3(subsets=(1, 1, 1, 1, 1, 1, 1), set_labels = ('AP', 'PP', 'ML'))
v.get_label_by_id('100').set_text('6198')
# v.get_label_by_id('100').set_color('blue')
v.get_label_by_id('101').set_text('25')
v.get_label_by_id('110').set_text('16')
v.get_label_by_id('010').set_text('14')
v.get_label_by_id('001').set_text('6')
v.get_label_by_id('011').set_text('0')
v.get_label_by_id('111').set_text('1 (CFH)')
c = venn3_circles(subsets=(1, 1, 1, 1, 1, 1, 1), linestyle='dashed')
# Set colors for the regions
v.get_patch_by_id('100').set_color('#52414c')
v.get_patch_by_id('101').set_color(mix_multiple_colors(['#52414c','#b5aa9d']))
v.get_patch_by_id('110').set_color(mix_multiple_colors(['#52414c','#7c90a0']))
v.get_patch_by_id('010').set_color('#7c90a0')
v.get_patch_by_id('001').set_color('#b5aa9d')
v.get_patch_by_id('011').set_color(mix_multiple_colors(['#7c90a0','#b5aa9d']))
v.get_patch_by_id('111').set_color(mix_multiple_colors(['#52414c','#7c90a0','#b5aa9d']))
plt.savefig(f'/home/chshu/Nima Lab/project/EPOCH/result/multiomics/graph/univariate_venn_diagram.png',format="png", dpi=300)
plt.show()


# In[50]:


#getting top features
directory_path=""
AP_top_feature=[]
AP_top_10_feature=[]
for filename in os.listdir(directory_path):
    if (filename.startswith("FAA_PE")) and (filename.endswith(".xlsx")) and ("AP" in filename):
        top_feature_round={}
        for i,sheet_name in enumerate(pd.ExcelFile(directory_path+"/"+filename).sheet_names):
            temp_df=pd.read_excel(directory_path+"/"+filename,sheet_name)
            top_feature_round[i]=temp_df.iloc[:,0].tolist()
        AP_top_feature+=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))]
        AP_top_10_feature+=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))][:10]


# In[51]:


#getting top features
directory_path=""
PP_top_feature=[]
PP_top_10_feature=[]
for filename in os.listdir(directory_path):
    if (filename.startswith("FAA_PE")) and (filename.endswith(".xlsx")) and ("PP" in filename):
        top_feature_round={}
        for i,sheet_name in enumerate(pd.ExcelFile(directory_path+"/"+filename).sheet_names):
            temp_df=pd.read_excel(directory_path+"/"+filename,sheet_name)
            if temp_df.shape[1]==2:
                top_feature_round[i]=temp_df.iloc[:,0].tolist()
        PP_top_feature+=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))]
        PP_top_10_feature+=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))][:10]


# In[52]:


#getting top features
directory_path=""
ML_top_feature=[]
ML_top_10_feature=[]
for filename in os.listdir(directory_path):
    if (filename.startswith("FAA_PE")) and (filename.endswith(".xlsx")) and ("ML" in filename):
        top_feature_round={}
        for i,sheet_name in enumerate(pd.ExcelFile(directory_path+"/"+filename).sheet_names):
            temp_df=pd.read_excel(directory_path+"/"+filename,sheet_name)
            if temp_df.shape[1]==2:
                top_feature_round[i]=temp_df.iloc[:,0].tolist()
        ML_top_feature+=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))]
        ML_top_10_feature+=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))][:10]


# In[5]:


#correlation network data
cn_corr=pd.read_feather("Data/cn_corr.feather")
cn_p=pd.read_feather("Data/cn_p.feather")
cn_embedding=pd.read_csv("Data/cn_embedding.csv")


# In[58]:


import matplotlib
def correlation_network(feature_name,cn_embedding_,cn_corr_,cn_p_,o_corr,o_pv,
                                top_feature,top_10_feature,proteomics_info=proteomics_info,
                        metabolomics_dict={'9.44_343.2852m/z':"10,20-Dihydroxyeicosanoic acid","6.79_365.2313m/z":"Dihydrocortisol",
                   '3.49_236.0231m/z':"S-Cysteinosuccinic acid","2.36_212.1183m/z":"C13H13N3"},
                        draw_label=False,cn_size=[9,9],scale=100,file_name=""):
    cn_embedding=cn_embedding_.copy()
    cn_corr=cn_corr_.copy()
    cn_p=cn_p_.copy()
    #align cn_embedding, cn_corr, cn_p and create embeddings, corr, p , n_feature
    f_ascending_abs_corr=list(np.asarray(feature_name)[np.argsort(abs(o_corr))])
    o_pv=o_pv[np.argsort(abs(o_corr))]
    o_corr=o_corr[np.argsort(abs(o_corr))]
    cn_embedding=cn_embedding[cn_embedding['feature'].isin(f_ascending_abs_corr)]
    cn_embedding['feature'] = pd.Categorical(cn_embedding['feature'], categories=f_ascending_abs_corr, ordered=True)
    cn_embedding=cn_embedding.sort_values('feature').reset_index(drop=True)
    embeddings=cn_embedding[["dim1","dim2"]].values
    cn_corr.set_index(cn_corr.columns,inplace=True)
    cn_p.set_index(cn_p.columns,inplace=True)
    corr=cn_corr.loc[f_ascending_abs_corr,f_ascending_abs_corr].values
    p=cn_p.loc[f_ascending_abs_corr,f_ascending_abs_corr].values
    n_features=len(feature_name)
    #create category for each predictor
    f_label=[]
    f_colors = []
    top_index=[]
    top_10_index=[]
    normal_index=[]
    for i,feature in enumerate(f_ascending_abs_corr):
        if feature in top_feature:
            f_colors.append(matplotlib.colors.LinearSegmentedColormap.from_list \
                        ("", [(0.0, 'blue'),(0.5,"lightgrey"), (1.0, 'red')]) \
                        (matplotlib.colors.CenteredNorm(halfrange=2.2)(o_corr[i])))
            if feature in top_10_feature:
                f_label.append(feature)
                top_10_index.append(i)
            else:
                f_label.append("")
                top_index.append(i)
        else:
            f_colors.append(lighten_color(matplotlib.colors.LinearSegmentedColormap.from_list \
                        ("", [(0.0, 'blue'),(0.5,"lightgrey"), (1.0, 'red')]) \
                        (matplotlib.colors.CenteredNorm(halfrange=2.2)(o_corr[i])),0.2))
            f_label.append("")
            normal_index.append(i)
    # initialize nodes with node properties
    nodes = [
        (i, {"feature_name":f_label[i],
             "color": f_colors[i],
             "p value":o_pv[i] # p value of the correlation between predictors and outcome
            })
        for i in range(n_features)
    ]
    # initialize edges with edge properties
    edges = []
    normal_edges_index=[]
    top_edges_index=[]
    for src in range(n_features):
        for dst in range(n_features):
            if src < dst and np.abs(corr[src, dst]) >= 0.5 and p[src, dst]<=0.05:
                edges.append((src, dst, {"correlation": corr[src, dst]}))
                if f_ascending_abs_corr[src] in top_feature and f_ascending_abs_corr[dst] in top_feature:
                    top_edges_index.append((src, dst))
                else:
                    normal_edges_index.append((src, dst))
    #G
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    #draw plot
    plt.figure(figsize=cn_size)
    if len(top_edges_index)!=0:
        nx.draw_networkx_edges(G,pos=embeddings,edgelist=top_edges_index,edge_color="lightgrey",alpha=1).set_zorder(1)
    nx.draw_networkx_edges(G,pos=embeddings,edgelist=normal_edges_index,edge_color=lighten_color("lightgrey",0.2),alpha=0.5).set_zorder(0)
    
    nx.draw_networkx_nodes(G,pos=embeddings,
                                 node_size=np.multiply(-np.log10(list( map(nx.get_node_attributes(G, "p value").get, normal_index) )),scale),
                                 node_color=list( map(nx.get_node_attributes(G, "color").get, normal_index) ),
                                 nodelist=normal_index,
                                 alpha=1,
                                 edgecolors=None).set_zorder(0.5)
    nx.draw_networkx_nodes(G,pos=embeddings,
                                 node_size=np.multiply(-np.log10(list( map(nx.get_node_attributes(G, "p value").get, top_index) )),scale),
                                 node_color=list( map(nx.get_node_attributes(G, "color").get, top_index) ),
                                 nodelist=top_index,
                                 alpha=1,
                                 edgecolors=None).set_zorder(1.5)
    nx.draw_networkx_nodes(G,pos=embeddings,
                                 node_size=np.multiply(-np.log10(list( map(nx.get_node_attributes(G, "p value").get, top_10_index) )),scale),
                                 node_color=list( map(nx.get_node_attributes(G, "color").get, top_10_index) ),
                                 nodelist=top_10_index,
                                 alpha=1,
                                 edgecolors="k").set_zorder(2)
    if draw_label:
        text=[]

        #UM_ is for unannotated metabolites since it's name is too long
        for f in top_10_feature:
            if f in proteomics_info.AptName.values:
                shown_name=proteomics_info[proteomics_info.AptName==f].EntrezGeneSymbol.values[0]+"\n(Proteomics)"
            elif f in metabolomics_dict:
                shown_name=metabolomics_dict[f]
            else:
                shown_name=f
            text.append(plt.text(cn_embedding[cn_embedding['feature']==f].dim1.values[0],
                                     cn_embedding[cn_embedding['feature']==f].dim2.values[0],shown_name))
        adjust_text(text, 
                    force_text=0.2,
#             expand_points=(1, 1), expand_text=(1, 1),
            arrowprops=dict(arrowstyle="-", color='black', lw=0.5))

    plt.axis('off')
    plt.savefig(f'{file_name}_cn.png',format="png", dpi=300)
    plt.show()
    plt.close()


# In[59]:


metabolomics_dict={'9.44_343.2852m/z':"10,20-Dihydroxyeicosanoic acid\n(Metabolomics)",
                   "6.79_365.2313m/z":"Dihydrocortisol\n(Metabolomics)",
                   'LPE.18:0':"LPE.18:0\n(Lipidomics)",
                   'LPE.20:4':"LPE.20:4\n(Lipidomics)",
                   'CD8CM_CXCR4_IL18':"CD8CM_CXCR4_IL18\n(CyTOF)",
                   'FceRIaposDC_CD62L_LPS':'FceRIaposDC_CD62L_LPS\n(CyTOF)',
                   '3.49_236.0231m/z':"S-Cysteinosuccinic acid\n(Metabolomics)",
                   'PE.O-18:0/16:0':"PE.O-18:0/16:0\n(Lipidomics)",
                   'TG.54:2-FA18:2':"TG.54:2-FA18:2\n(Lipidomics)",
                   'Treg_CXCR4_IL18':'Treg_CXCR4_IL18\n(CyTOF)',
                   'FceRIaposDC_CPT1a_LPS':'FceRIaposDC_CPT1a_LPS\n(CyTOF)',
                   "2.36_212.1183m/z":"C13H13N3\n(Metabolomics)",
                  'PE.P-18:0/16:0':"PE.P-18:0/16:0\n(Lipidomics)",
                  'PE.17:0_22:4':"PE.17:0_22:4\n(Lipidomics)",
                   "Ki67CD8Tcell_pSTAT5_IL246":"Ki67CD8Tcell_pSTAT5_IL246\n(CyTOF)"
                  }


# In[154]:


correlation_network(feature_name,cn_embedding,cn_corr,cn_p,PE_AP_cohend,PE_AP_pvals_corrected,
                                AP_top_feature,AP_top_10_feature,metabolomics_dict=metabolomics_dict,
                        draw_label=True,cn_size=[6,6],scale=100,file_name="PE_AP")


# In[155]:


correlation_network(feature_name,cn_embedding,cn_corr,cn_p,PE_PP_cohend,PE_PP_pvals_corrected,
                                PP_top_feature,PP_top_10_feature,metabolomics_dict=metabolomics_dict,
                        draw_label=True,cn_size=[6,6],scale=100,file_name="PE_PP")


# In[156]:


correlation_network(feature_name,cn_embedding,cn_corr,cn_p,PE_ML_cohend,PE_ML_pvals_corrected,
                                ML_top_feature,ML_top_10_feature,metabolomics_dict=metabolomics_dict,
                        draw_label=True,cn_size=[6,6],scale=100,file_name="PE_ML")


# # outlier 

# In[415]:


def youdens_j(true_labels, pred_probs):
    fpr, tpr, thresholds = roc_curve(true_labels, pred_probs)
    
    # Specificity = 1 - FPR, Sensitivity = TPR
    J_scores = tpr - fpr
    best_idx = np.argmax(J_scores)
    
    best_threshold = thresholds[best_idx]
    best_J = J_scores[best_idx]
    
    return best_threshold, best_J


# ## pregnancy effect

# In[429]:


AP_threshold=youdens_j(multiomics_AP["Case/Control"].replace({"Case":1,"Control":0}).values,PE_AP_result["Late fusion"].values)[0]
PP_threshold=youdens_j(multiomics_PP["Case/Control"].replace({"Case":1,"Control":0}).values,PE_PP_result["Late fusion"].values)[0]
ML_threshold=youdens_j(multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values,PPML_test_result[0])[0]


# In[431]:


# Create DataFrame
AP_confusion_matrix_df = pd.DataFrame({
    "Subject ID":multiomics_AP["Subject ID"],
    'true_label': multiomics_AP["Case/Control"].replace({"Case":1,"Control":0}).values,
    "predicted_prob":PE_AP_result["Late fusion"].values,
    'predicted_label': (PE_AP_result["Late fusion"].values >= AP_threshold).astype(int),
})

# Add flag column for false positives
AP_confusion_matrix_df['false_positive_flag'] = ((AP_confusion_matrix_df['true_label'] == 0) & (AP_confusion_matrix_df['predicted_label'] == 1)).astype(int)
AP_confusion_matrix_df['false_negative_flag'] = ((AP_confusion_matrix_df['true_label'] == 1) & (AP_confusion_matrix_df['predicted_label'] == 0)).astype(int)
# Create DataFrame
PP_confusion_matrix_df = pd.DataFrame({
    "Subject ID":multiomics_PP["Subject ID"],
    'true_label': multiomics_PP["Case/Control"].replace({"Case":1,"Control":0}).values,
    "predicted_prob":PE_PP_result["Late fusion"].values,
    'predicted_label': (PE_PP_result["Late fusion"].values >= PP_threshold).astype(int),
})

# Add flag column for false positives
PP_confusion_matrix_df['false_positive_flag'] = ((PP_confusion_matrix_df['true_label'] == 0) & (PP_confusion_matrix_df['predicted_label'] == 1)).astype(int)
PP_confusion_matrix_df['false_negative_flag'] = ((PP_confusion_matrix_df['true_label'] == 1) & (PP_confusion_matrix_df['predicted_label'] == 0)).astype(int)
# Create DataFrame
ML_confusion_matrix_df = pd.DataFrame({
    "Subject ID":multiomics_ML["Subject ID"],
    'true_label': multiomics_ML["Case/Control"].replace({"Case":1,"Control":0}).values,
    "predicted_prob":PPML_test_result[0],
    'predicted_label': (PPML_test_result[0] >= ML_threshold).astype(int),
})

# Add flag column for false positives
ML_confusion_matrix_df['false_positive_flag'] = ((ML_confusion_matrix_df['true_label'] == 0) & (ML_confusion_matrix_df['predicted_label'] == 1)).astype(int)
ML_confusion_matrix_df['false_negative_flag'] = ((ML_confusion_matrix_df['true_label'] == 1) & (ML_confusion_matrix_df['predicted_label'] == 0)).astype(int)
#
AP_confusion_matrix_df["Subject ID"]=AP_confusion_matrix_df["Subject ID"].astype(str)
PP_confusion_matrix_df["Subject ID"]=PP_confusion_matrix_df["Subject ID"].astype(str)
ML_confusion_matrix_df["Subject ID"]=ML_confusion_matrix_df["Subject ID"].astype(str)
#
PP_confusion_matrix_df['false_negative_flag']=PP_confusion_matrix_df['false_negative_flag'].replace({0:"True positive",1:"Fasle negative"})
ML_confusion_matrix_df['false_negative_flag']=ML_confusion_matrix_df['false_negative_flag'].replace({0:"True positive",1:"Fasle negative"})


# In[425]:


PP_confusion_matrix_df=PP_confusion_matrix_df.merge(PP_meta[["Subject ID","Age @ Sampling (Years)",
                                                             'Parity term (Not including study pregnancy)', 'Parity (pre term)',
                                                             'Parity SAB or TAB', 'Parity Living',"Severity Measures (GHBP, not severe PE, severe PE, HELLP)"
                                                            ]],on="Subject ID").merge(confounder_PP.drop('Case/Control', axis=1),on="Subject ID")
ML_confusion_matrix_df=ML_confusion_matrix_df.merge(ML_meta[["Subject ID","Age @ Sampling","Parity @ Sampling","Severity (Gestational hypertension, Preclampsia-mild w/o SF, Preclampsia-severe w/ SF, HELLP)"]],on="Subject ID").merge(confounder_ML.drop('Case/Control', axis=1),on="Subject ID")


# In[426]:


PP_confusion_matrix_df["Severity Measures (GHBP, not severe PE, severe PE, HELLP)"]=PP_confusion_matrix_df["Severity Measures (GHBP, not severe PE, severe PE, HELLP)"].replace({
    'GHBP': 1,
    'GHBP PP':np.nan,
    'Preeclampsia-mild (w/o SF)': 2,
    'Preeclampsia-severe (w/ SF)':3,
    'HELLP':4
})
ML_confusion_matrix_df["Severity (Gestational hypertension, Preclampsia-mild w/o SF, Preclampsia-severe w/ SF, HELLP)"]=ML_confusion_matrix_df["Severity (Gestational hypertension, Preclampsia-mild w/o SF, Preclampsia-severe w/ SF, HELLP)"].replace({
    'Gestational hypertension':1,
    'Preeclampsia-mild, w/o SF (severe features)':2,
    'Preeclampsia-severe, w/ SF (severe features)':3,
    'HELLP':4,
    'Other':np.nan,
})
PP_confusion_matrix_df.loc[PP_confusion_matrix_df['BMI measurement categories 0=at the study visit; 1=at a clinic visit the same day as the study visit; 2=at a clinic visit within 3 weeks of the study visit; or 3=at a clinic visit more than 3 weeks from the study visit'] == 3, 'BMI @ Sampling'] = np.nan
ML_confusion_matrix_df.loc[ML_confusion_matrix_df['BMI measurement categories 0=at the study visit; 1=at a clinic visit the same day as the study visit; 2=at a clinic visit within 3 weeks of the study visit; or 3=at a clinic visit more than 3 weeks from the study visit'] == 3, 'BMI @ Sampling'] = np.nan


# In[427]:


from statannotations.Annotator import Annotator
from statannot import add_stat_annotation
order= ["True positive","Fasle negative"]
pairs= [("True positive","Fasle negative")]
for cov in ["Age @ Sampling (Years)",
            'Parity term (Not including study pregnancy)', 'Parity (pre term)',
            'Parity SAB or TAB', 'Parity Living',"Severity Measures (GHBP, not severe PE, severe PE, HELLP)",
            "BMI @ Sampling","GA or Time since last Delivery"
           ]:
    print(cov)
    plt.figure(1,figsize=[4,4])
    ax=sns.boxplot(data=PP_confusion_matrix_df[PP_confusion_matrix_df.true_label==1],x="false_negative_flag", y=cov, showmeans=True,order=order);
    annotator = Annotator(ax, pairs, data=PP_confusion_matrix_df[PP_confusion_matrix_df.true_label==1],x="false_negative_flag", y=cov,order=order)
    annotator.configure(test='Mann-Whitney', text_format='star', loc='inside').apply_and_annotate()
    plt.show()
    plt.close()


# In[109]:


from statannotations.Annotator import Annotator
from statannot import add_stat_annotation
order= ["True positive","Fasle negative"]
pairs= [("True positive","Fasle negative")]
for cov in ["Age @ Sampling","Parity @ Sampling",
            "Severity (Gestational hypertension, Preclampsia-mild w/o SF, Preclampsia-severe w/ SF, HELLP)",
            "BMI @ Sampling","GA or Time since last Delivery"
            
           ]:
    print(cov)
    plt.figure(1,figsize=[4,4])
    ax=sns.boxplot(data=ML_confusion_matrix_df[ML_confusion_matrix_df.true_label==1],x="false_negative_flag", y=cov, showmeans=True,order=order);
    annotator = Annotator(ax, pairs, data=ML_confusion_matrix_df[ML_confusion_matrix_df.true_label==1],x="false_negative_flag", y=cov,order=order)
    annotator.configure(test='Mann-Whitney', text_format='star', loc='inside').apply_and_annotate()
    plt.show()
    plt.close()


# # enrichment analysis

# ## protein

# In[310]:


import gseapy as gp
def protein_enrichment_analysis(significant_proteins,filename,background_proteins=proteomics_info[proteomics_info.AptName.isin(multiomics_AP.columns.tolist())].EntrezGeneSymbol.tolist()):
    #over representation
    enr = gp.enrichr(gene_list=significant_proteins, 
                 gene_sets=['WikiPathways_2024_Human'],# Here you can choose whatever database you like #check what are the databased (gp.get_library_name(organism='Human'))
                 background=background_proteins,
                 organism='human', # don't forget to set organism to the one you desired
                 outdir=None, # don't write to disk
                )
    enr.results.to_csv(f'{filename}_proteomics_enrichment.csv',index=False)
    return enr.results


# In[311]:


protein_enrichment_AP=protein_enrichment_analysis(proteomics_info[proteomics_info.AptName.isin(univariate_result[(univariate_result.feature.isin(proteomics_info.AptName.tolist()))&(univariate_result.AP_pv<=0.05)].feature.tolist())].EntrezGeneSymbol.tolist(),"PE_AP")


# In[312]:


protein_enrichment_PP=protein_enrichment_analysis(proteomics_info[proteomics_info.AptName.isin(univariate_result[(univariate_result.feature.isin(proteomics_info.AptName.tolist()))&(univariate_result.PP_pv<=0.05)].feature.tolist())].EntrezGeneSymbol.tolist(),"PE_PP")


# In[313]:


protein_enrichment_ML=protein_enrichment_analysis(proteomics_info[proteomics_info.AptName.isin(univariate_result[(univariate_result.feature.isin(proteomics_info.AptName.tolist()))&(univariate_result.ML_pv<=0.05)].feature.tolist())].EntrezGeneSymbol.tolist(),"PE_ML")


# In[78]:


from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
class DotPlot(object):
    def __init__(
        self,
        df: pd.DataFrame,
        x: Optional[str] = None,
        y: str = "Term",
        hue: str = "Adjusted P-value",
        dot_scale: float = 5.0,
        x_order: Optional[List[str]] = None,
        y_order: Optional[List[str]] = None,
        thresh: float = 0.05,
        n_terms: int = 10,
        title: str = "",
        figsize: Tuple[float, float] = (6, 5.5),
        cmap: str = "viridis_r",
        ofname: Optional[str] = None,
        **kwargs,
    ):
        """Visualize GSEApy Results with categorical scatterplot
        When multiple datasets exist in the input dataframe, the `x` argument is your friend.

        :param df: GSEApy DataFrame results.
        :param x: Categorical variable in `df` that map the x-axis data. Default: None.
        :param y: Categorical variable in `df` that map the y-axis data. Default: Term.
        :param hue: Grouping variable that will produce points with different colors.
                    Can be either categorical or numeric

        :param x_order: bool, array-like list. Default: False.
                        If True, peformed hierarchical_clustering on X-axis.
                        or input a array-like list of `x` categorical levels.

        :param x_order: bool, array-like list. Default: False.
                        If True, peformed hierarchical_clustering on Y-axis.
                        or input a array-like list of `y` categorical levels.

        :param title: Figure title.
        :param thresh: Terms with `column` value < cut-off are shown. Work only for
                    ("Adjusted P-value", "P-value", "NOM p-val", "FDR q-val")
        :param n_terms: Number of enriched terms to show.
        :param dot_scale: float, scale the dot size to get proper visualization.
        :param figsize: tuple, matplotlib figure size.
        :param cmap: Matplotlib colormap for mapping the `column` semantic.
        :param ofname: Output file name. If None, don't save figure
        :param marker: The matplotlib.markers. See https://matplotlib.org/stable/api/markers_api.html
        """
        self.marker = "o"
        if "marker" in kwargs:
            self.marker = kwargs["marker"]
        self.y = y
        self.x = x
        self.x_order = x_order
        self.y_order = y_order
        self.hue = str(hue)
        self.colname = str(hue)
        self.figsize = figsize
        self.cmap = cmap
        self.ofname = ofname
        self.scale = dot_scale
        self.title = title
        self.n_terms = n_terms
        self.thresh = thresh
        self.data = self.process(df)
        plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

    def isfloat(self, x):
        try:
            float(x)
        except:
            return False
        else:
            return True

    def process(self, df: pd.DataFrame):
        # check if any values in `df[colname]` can't be coerced to floats
        can_be_coerced = df[self.colname].map(self.isfloat).sum()
        if can_be_coerced < len(df):
            msg = "some value in %s could not be typecast to `float`" % self.colname
            raise ValueError(msg)
        # subset
        mask = df[self.colname] <= self.thresh
        if self.colname in ["Combined Score", "NES", "ES", "Odds Ratio"]:
            mask.loc[:] = True

        df = df.loc[mask]
        if len(df) < 1:
            msg = "Warning: No enrich terms when cutoff = %s" % self.thresh
            raise ValueError(msg)
        self.cbar_title = self.colname
        # clip GSEA lower bounds
        # if self.colname in ["NOM p-val", "FDR q-val"]:
        #     df[self.colname].clip(1e-5, 1.0, inplace=True)
        # sorting the dataframe for better visualization
        if self.colname in ["Adjusted P-value", "P-value", "NOM p-val", "FDR q-val"]:
            # get top_terms
            df = df.sort_values(by=self.colname)
            df[self.colname].replace(
                0, method="bfill", inplace=True
            )  ## asending order, use bfill
            df = df.assign(p_inv=np.log10(1 / df[self.colname].astype(float)))
            self.colname = "p_inv"
            self.cbar_title = r"$\log_{10} \frac{1}{P val}$"

        # get top terms; sort ascending
        if (self.x is not None) and (self.x in df.columns):
            # get top term of each group
            df = (
                df.groupby(self.x)
                .apply(lambda _x: _x.sort_values(by=self.colname).tail(self.n_terms))
                .reset_index(drop=True)
            )
        else:
            df = df.sort_values(by=self.colname).tail(self.n_terms)  # acending
        # get scatter area
        if df.columns.isin(["Overlap", "Tag %"]).any():
            ol = df.columns[df.columns.isin(["Overlap", "Tag %"])]
            temp = (
                df[ol].squeeze(axis=1).str.split("/", expand=True).astype(int)
            )  # axis=1, in case you have only 1 row
            df = df.assign(Hits_ratio=temp.iloc[:, 0] / temp.iloc[:, 1])
        else:
            df = df.assign(Hits_ratio=1.0)  # if Overlap column missing
        return df

    def _hierarchical_clustering(self, mat, method, metric) -> List[int]:
        # mat.shape -> [n_sample, m_features]
        Y0 = sch.linkage(mat, method=method, metric=metric)
        Z0 = sch.dendrogram(
            Y0,
            orientation="left",
            # labels=mat.index,
            no_plot=True,
            distance_sort="descending",
        )
        idx = Z0["leaves"][::-1]  # reverse the order to make the view better
        return idx

    def get_x_order(
        self, method: str = "single", metric: str = "euclidean"
    ) -> List[str]:
        """See scipy.cluster.hierarchy.linkage()
        Perform hierarchical/agglomerative clustering.
        Return categorical order.
        """
        if hasattr(self.x_order, "__len__"):
            return self.x_order
        mat = self.data.pivot(
            index=self.y,
            columns=self.x,
            values=self.colname,  # [self.colname, "Hits_ratio"],
        ).fillna(0)
        idx = self._hierarchical_clustering(mat.T, method, metric)
        return list(mat.columns[idx])

    def get_y_order(
        self, method: str = "single", metric: str = "euclidean"
    ) -> List[str]:
        """See scipy.cluster.hierarchy.linkage()
        Perform hierarchical/agglomerative clustering.
        Return categorical order.
        """
        if hasattr(self.y_order, "__len__"):
            return self.y_order
        mat = self.data.pivot(
            index=self.y,
            columns=self.x,
            values=self.colname,  # [self.colname, "Hits_ratio"],
        ).fillna(0)
        idx = self._hierarchical_clustering(mat, method, metric)
        return list(mat.index[idx])

    def get_ax(self):
        """
        setup figure axes
        """
        # create fig
        if hasattr(sys, "ps1") and (self.ofname is None):
            # working inside python console, show figure
            fig = plt.figure(figsize=self.figsize)
        else:
            # If working on commandline, don't show figure
            fig = Figure(figsize=self.figsize)
            _canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        self.fig = fig
        return ax

    def set_x(self):
        """
        set x-axis's value
        """
        x = self.x
        xlabel = ""
        # set xaxis values, so you could get dotplot
        if (x is not None) and (x in self.data.columns):
            xlabel = x
        elif "Combined Score" in self.data.columns:
            xlabel = "Combined Score"
            x = xlabel
        elif "Odds Ratio" in self.data.columns:
            xlabel = "Odds Ratio"
            x = xlabel
        elif "NES" in self.data.columns:
            xlabel = "NES"
            x = xlabel
        else:
            # revert back to p_inv
            x = self.colname
            xlabel = self.cbar_title

        return x, xlabel

    def scatter(
        self,
        outer_ring: bool = False,
    ):
        """
        build scatter
        """
        # scatter colormap range
        # df = df.assign(colmap=self.data[self.colname].round().astype("int"))
        # make area bigger to better visualization
        # area = df["Hits_ratio"] * plt.rcParams["lines.linewidth"] * 100
        df = self.data.assign(
            area=(
                self.data["Hits_ratio"] * self.scale * plt.rcParams["lines.markersize"]
            ).pow(2)
        )
        colmap = df[self.colname].astype(int)
        vmin = np.percentile(colmap.min(), 2)
        vmax = np.percentile(colmap.max(), 98)
        # vmin = np.percentile(df.colmap.min(), 2)
        # vmax = np.percentile(df.colmap.max(), 98)
        ax = self.get_ax()
        # if self.x is None:
        x, xlabel = self.set_x()
        y = self.y
        # set x, y order
        xunits = UnitData(self.get_x_order()) if self.x_order else None
        yunits = UnitData(self.get_y_order()) if self.y_order else None

        # outer ring
        if outer_ring:
            smax = df["area"].max()
            # TODO:
            # Matplotlib BUG: when setting edge colors,
            # there's the center of scatter could not aligned.
            # Must set backend to TKcario... to fix it
            # Instead, I just add more dots in the plot to get the ring
            blk_sc = ax.scatter(
                x=x,
                y=y,
                s=smax * 1.6,
                edgecolors="none",
                c="black",
                data=df,
                marker=self.marker,
                xunits=xunits,  # set x categorical order
                yunits=yunits,  # set y categorical order
                zorder=0,
            )
            wht_sc = ax.scatter(
                x=x,
                y=y,
                s=smax * 1.3,
                edgecolors="none",
                c="white",
                data=df,
                marker=self.marker,
                xunits=xunits,  # set x categorical order
                yunits=yunits,  # set y categorical order
                zorder=1,
            )
            # data = np.array(rg.get_offsets()) # get data coordinates
        # inner circle
        sc = ax.scatter(
            x=x,
            y=y,
            data=df,
            s="area",
            edgecolors="none",
            c=self.colname,
            cmap=self.cmap,
            vmin=vmin,
            vmax=vmax,
            marker=self.marker,
            xunits=xunits,  # set x categorical order
            yunits=yunits,  # set y categorical order
            zorder=2,
        )
        ax.set_xlabel(xlabel, fontsize=18)#, fontweight="bold"
        # ax.set_ylim(-1,5)
        ax.xaxis.set_tick_params(labelsize=16)
        ax.yaxis.set_tick_params(labelsize=18)
        ax.set_axisbelow(True)  # set grid blew other element
        ax.grid(axis="y", zorder=-1)  # zorder=-1.0
        ax.margins(x=0.25)

        # We change the fontsize of minor ticks label
        # ax.tick_params(axis='y', which='major', labelsize=16)
        # ax.tick_params(axis='both', which='minor', labelsize=14)

        # scatter size legend
        # we use the *func* argument to supply the inverse of the function
        # used to calculate the sizes from above. The *fmt* ensures to string you want
        handles, labels = sc.legend_elements(
            prop="sizes",
            num=3,  #
            fmt="{x:.2f}",
            color="gray",
            func=lambda s: np.sqrt(s) / plt.rcParams["lines.markersize"] / self.scale,
        )
        ax.legend(
            handles,
            labels,
            title="% Genes\nin set",
            bbox_to_anchor=(1.02, 0.9),
            loc="upper left",
            frameon=False,
            labelspacing=1.0,
            title_fontsize=13,
            fontsize=13
        )
        ax.set_title(self.title, fontsize=18, fontweight="bold")#
        self.add_colorbar(sc)

        return ax

    def add_colorbar(self, sc):
        """
        :param sc: matplotlib.Scatter
        """
        # colorbar
        # cax = fig.add_axes([1.0, 0.20, 0.03, 0.22])
        cbar = self.fig.colorbar(
            sc,
            shrink=0.25,
            aspect=10,
            anchor=(0.0, 0.2),  # (0.0, 0.2),
            location="right"
            # cax=cax,
        )
        # cbar.ax.tick_params(direction='in')
        cbar.ax.yaxis.set_tick_params(
            color="white", direction="in", left=True, right=True,labelsize=13
        )
        cbar.ax.set_title(self.cbar_title, loc="left", fontsize=13)#, fontweight="bold"
        for key, spine in cbar.ax.spines.items():
            spine.set_visible(False)

    def barh(self, color=None, group=None, ax=None):
        """
        Barplot
        """
        if ax is None:
            ax = self.get_ax()
        x, xlabel = self.set_x()
        bar = self.data.plot.barh(
            x=self.y, y=self.colname, alpha=0.75, fontsize=16, ax=ax
        )
        if self.hue in ["Adjusted P-value", "P-value", "FDR q-val", "NOM p-val"]:
            xlabel = r"$- \log_{10}$ (%s)" % self.hue
        else:
            xlabel = self.hue
        bar.set_xlabel(xlabel, fontsize=16, fontweight="bold")
        bar.set_ylabel("")
        bar.set_title(self.title, fontsize=24, fontweight="bold")
        bar.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        # get default color cycle
        if (not isinstance(color, str)) and hasattr(color, "__len__"):
            _colors = list(color)
        else:
            prop_cycle = plt.rcParams["axes.prop_cycle"]
            _colors = prop_cycle.by_key()["color"]
        colors = _colors
        # remove old legend first
        bar.legend_.remove()
        if (group is not None) and (group in self.data.columns):
            num_grp = self.data[group].value_counts(sort=False)
            # set colors for each bar (groupby hue)
            colors = []
            legend_elements = []
            for i, n in enumerate(num_grp):
                # cycle _colors if num_grp > len(_colors)
                c = _colors[i % len(_colors)]
                colors += [c] * n
                ele = Line2D(
                    xdata=[0],
                    ydata=[0],
                    marker="o",
                    color="w",
                    label=num_grp.index[i],
                    markerfacecolor=c,
                    markersize=8,
                )
                legend_elements.append(ele)
            # add custom legend
            ax.legend(
                handles=legend_elements,
                loc="upper left",
                title=group,
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,
            )
        # update color of bars
        for j, b in enumerate(ax.patches):
            c = colors[j % len(colors)]
            b.set_facecolor(c)

        # self.adjust_spines(ax, spines=["left", "bottom"])
        for side in ["right", "top"]:
            ax.spines[side].set_visible(False)
        # set ticks
        ax.tick_params(axis="both", which="both", top=False, right=False)
        return ax

    def to_edgelist(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        return two dataframe of nodes, and edges
        """
        num_nodes = len(self.data)
        # build graph
        # G = nx.Graph()
        group_loc = None
        if self.x is not None:
            group_loc = self.data.columns.get_loc(self.x)
        term_loc = self.data.columns.get_loc(self.y)  # "Terms"
        if "Genes" in self.data.columns:
            gene_loc = self.data.columns.get_loc("Genes")
        elif "Lead_genes":
            gene_loc = self.data.columns.get_loc("Lead_genes")
        else:
            raise KeyError("Sorry, could not locate enriched gene list")
        # build graph
        # nodes = []
        nodes = self.data.reset_index(drop=True)
        nodes.index.name = "node_idx"
        genes = self.data.iloc[:, gene_loc].str.split(";")
        # ns_loc = self.data.columns.get_loc("Hits_ratio")
        edge_list = []
        for i in range(num_nodes):
            # nodes.append([i, self.data.iloc[i, term_loc], self.data.iloc[i, ns_loc]])
            # if group_loc is not None:
            #     nodes[-1].append(self.data.iloc[i, group_loc])
            for j in range(i + 1, num_nodes):
                set_i = set(genes.iloc[i])
                set_j = set(genes.iloc[j])
                ov = set_i.intersection(set_j)
                if len(ov) < 1:
                    continue
                jaccard_coefficient = len(ov) / len(set_i.union(set_j))
                overlap_coefficient = len(ov) / min(len(set_i), len(set_j))
                edge = [
                    i,
                    j,
                    self.data.iloc[i, term_loc],
                    self.data.iloc[j, term_loc],
                    jaccard_coefficient,
                    overlap_coefficient,
                    ",".join(ov),
                ]
                edge_list.append(edge)
                # G.add_edge(src,
                # targ,
                # jaccard= jaccard_coefficient,
                # overlap = overlap_coefficient,
                # genes = list(ov))
        edges = pd.DataFrame(
            edge_list,
            columns=[
                "src_idx",
                "targ_idx",
                "src_name",
                "targ_name",
                "jaccard_coef",
                "overlap_coef",
                "overlap_genes",
            ],
        )
        # node_c = ["node_idx", "node_name", "node_size"]
        # if group_loc is not None:
        #    node_c += ["node_group"]
        # nodes = pd.DataFrame(nodes, columns=node_c)
        return nodes, edges


# In[ ]:


def dotplot(
    df: pd.DataFrame,
    column: str = "Adjusted P-value",
    x: Optional[str] = None,
    y: str = "Term",
    x_order: Union[List[str], bool] = False,
    y_order: Union[List[str], bool] = False,
    title: str = "",
    cutoff: float = 0.05,
    top_term: int = 10,
    size: float = 5,
    figsize: Tuple[float, float] = (4, 6),
    cmap: str = "viridis_r",
    ofname: Optional[str] = None,
    xticklabels_rot: Optional[float] = None,
    yticklabels_rot: Optional[float] = None,
    marker: str = "o",
    show_ring: bool = False,
    **kwargs,
):
    """Visualize GSEApy Results with categorical scatterplot
    When multiple datasets exist in the input dataframe, the `x` argument is your friend.

    :param df: GSEApy DataFrame results.
    :param column: column name in `df` that map the dot colors. Default: Adjusted P-value.
    :param x: Categorical variable in `df` that map the x-axis data. Default: None.
    :param y: Categorical variable in `df` that map the y-axis data. Default: Term.

    :param x_order: bool, array-like list. Default: False.
                    If True, peformed hierarchical_clustering on X-axis.
                    or input a array-like list of `x` categorical levels.

    :param x_order: bool, array-like list. Default: False.
                    If True, peformed hierarchical_clustering on Y-axis.
                    or input a array-like list of `y` categorical levels.

    :param title: Figure title.
    :param cutoff: Terms with `column` value < cut-off are shown. Work only for
                   ("Adjusted P-value", "P-value", "NOM p-val", "FDR q-val")
    :param top_term: Number of enriched terms to show.
    :param size: float, scale the dot size to get proper visualization.
    :param figsize: tuple, matplotlib figure size.
    :param cmap: Matplotlib colormap for mapping the `column` semantic.
    :param ofname: Output file name. If None, don't save figure
    :param marker: The matplotlib.markers. See https://matplotlib.org/stable/api/markers_api.html
    :param show_ring bool: Whether to draw outer ring.

    :return: matplotlib.Axes. return None if given ofname.
             Only terms with `column` <= `cut-off` are plotted.
    """
    if "group" in kwargs:
        warnings.warn("group is deprecated; use x instead", DeprecationWarning, 2)
        return

    dot = DotPlot(
        df=df,
        x=x,
        y=y,
        x_order=x_order,
        y_order=y_order,
        hue=column,
        title=title,
        thresh=cutoff,
        n_terms=int(top_term),
        dot_scale=size,
        figsize=figsize,
        cmap=cmap,
        ofname=ofname,
        marker=marker,
    )
    ax = dot.scatter(outer_ring=show_ring)

    if xticklabels_rot:
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_rotation(xticklabels_rot)

    if yticklabels_rot:
        for label in ax.get_yticklabels():
            label.set_ha("right")
            label.set_rotation(yticklabels_rot)

    if ofname is None:
        return ax
    dot.fig.savefig(ofname, bbox_inches="tight", dpi=300)


# In[57]:


dotplot(protein_enrichment_AP,
          column="Adjusted P-value",
#               x='Gene_set', # set x axis, so you could do a multi-sample/library comparsion
          top_term=10,
          title = "WikiPathways_2024_Human",
        size=5,
#         figsize=(4,4),
#           xticklabels_rot=45, # rotate xtick labels
          show_ring=True, # set to False to revmove outer ring
          marker='o',
        ofname=f'PE_AP_protein_enrichment',
         )


# In[79]:


dotplot(protein_enrichment_PP,
          column="Adjusted P-value",
#               x='Gene_set', # set x axis, so you could do a multi-sample/library comparsion
          top_term=10,
          title = "WikiPathways_2024_Human",
        size=20,
#         figsize=(4,4),
#           xticklabels_rot=45, # rotate xtick labels
          show_ring=True, # set to False to revmove outer ring
          marker='o',
        ofname=f'PE_PP_protein_enrichment',
         )


# In[80]:


dotplot(protein_enrichment_ML,
          column="Adjusted P-value",
#               x='Gene_set', # set x axis, so you could do a multi-sample/library comparsion
          top_term=10,
          title = "WikiPathways_2024_Human",
        size=50,
#         figsize=(4,4),
#           xticklabels_rot=45, # rotate xtick labels
          show_ring=True, # set to False to revmove outer ring
          marker='o',
        ofname=f'PE_ML_protein_enrichment',
         )


# ### overlap

# In[43]:


protein_enrichment_overlap=['Complement And Coagulation Cascades WP558','Dengue 2 Interactions With Complement And Coagulation Cascades WP3896']


# In[47]:


protein_enrichment_AP["Time"]="AP"
protein_enrichment_PP["Time"]="PP"
protein_enrichment_ML["Time"]="ML"


# In[107]:


protein_enrichment = pd.concat([protein_enrichment_AP[["Time","Term","Adjusted P-value","Odds Ratio","Combined Score"]],
                                protein_enrichment_PP[["Time","Term","Adjusted P-value","Odds Ratio","Combined Score"]],
                                protein_enrichment_ML[["Time","Term","Adjusted P-value","Odds Ratio","Combined Score"]]], axis=0, ignore_index=True)


# In[108]:


protein_enrichment=protein_enrichment[protein_enrichment.Term.isin(protein_enrichment_overlap)].reset_index(drop=True)
protein_enrichment["Adjusted P-value"]=-np.log10(protein_enrichment["Adjusted P-value"])
protein_enrichment.rename(columns={"Adjusted P-value":"-log(Adjusted P-value)"},inplace=True)


# In[109]:


protein_enrichment["Term"]=protein_enrichment["Term"].replace({'Dengue 2 Interactions With Complement And Coagulation Cascades WP3896':'Dengue 2 Interactions With Complement\nAnd Coagulation Cascades WP3896'})


# In[200]:


# Create FacetGrid with 3 rows based on 'Category'
g = sns.FacetGrid(protein_enrichment, row='Time', height=1.5, aspect=4, sharex=True, sharey=True)
size_norm=(protein_enrichment['-log(Adjusted P-value)'].min(), protein_enrichment['-log(Adjusted P-value)'].max())
hue_norm=(protein_enrichment['Combined Score'].min(), protein_enrichment['Combined Score'].max())
# Map scatterplot to each row
g.map_dataframe(
    sns.scatterplot,
    x='Odds Ratio',
    y='Term',
    size='-log(Adjusted P-value)',
    hue='Combined Score',
    palette='viridis',
    legend=False,  # turn off legend for individual plots
    sizes=(100, 300),
    size_norm=size_norm,
    hue_norm=hue_norm,
    edgecolor="black"
)

# Add colorbar manually
norm = plt.Normalize(protein_enrichment['Combined Score'].min(), protein_enrichment['Combined Score'].max())
sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
sm.set_array([])

# plt.subplots_adjust(right=0.85)
cbar_ax = g.fig.add_axes([1, 0.45, 0.02, 0.5])
g.fig.colorbar(sm, cax=cbar_ax, label='Combined Score')

from matplotlib.lines import Line2D

# Choose some example values from your -log10(p_adj) column to illustrate
size_values = [-np.log10(0.05), 2, 3]  # representative values
size_scale = (100, 300)    # the same sizes used in the plot
show_values=[0.05,0.01,0.001]
# Normalize sizes for the legend
min_val, max_val = min(protein_enrichment['-log(Adjusted P-value)']), max(protein_enrichment['-log(Adjusted P-value)'])
size_norm = lambda x: size_scale[0] + (x - min_val) / (max_val - min_val) * (size_scale[1] - size_scale[0])

legend_handles = [
    Line2D(
        [0], [0],
        marker='o',
        color='w',
        label=f'{show_values[i]}',
        markerfacecolor='gray',
        markersize=(size_norm(val) ** 0.5)  # convert from pts² to diameter
    )
    for i,val in enumerate(size_values)
]
legend_ax = g.fig.add_axes([0.88, 0.08, 0.12, 0.05])
# Add to the plot (bottom left, for example)
legend_ax.legend(
    handles=legend_handles,
    title='-log10(adj.pv)',
    loc='lower left',
    bbox_to_anchor=((0.7, 1)),
    frameon=False
)
legend_ax.axis('off')
g.set(ylim=(-0.5, 1.5)) 
g.set(xlim=(-15, 90)) 
# Add overall labels if needed
g.set_axis_labels("Odds Ratio", "Term")
# plt.tight_layout()
plt.savefig(f'protein_enrichment.png',format="png", bbox_inches='tight',dpi=300)
plt.show()


# ## lipid

# In[210]:


def extract_lipid_details(molecule):
    unit_list=molecule.replace(":",".").replace("/",".").replace("_",".").replace("-",".")\
    .split(".")
    if unit_list[0] in ["CE",'FA','LPC',"LPE"]:
        Class=unit_list[0]
        total_cl=int(unit_list[1])
        total_cs=int(unit_list[2])
    elif unit_list[0] in ["Cer",'HexCER','LacCER','SM']:
        Class=unit_list[0]
        total_cl=int(unit_list[1][1:])+int(unit_list[3])
        total_cs=int(unit_list[2])+int(unit_list[4])
    elif unit_list[0] in ["DG",'PC',"PE"]:
        try:
            int(unit_list[1])
            Class=unit_list[0]
            total_cl=int(unit_list[1])+int(unit_list[3])
            total_cs=int(unit_list[2])+int(unit_list[4])
        except:
            Class=unit_list[0]+"."+unit_list[1]
            total_cl=int(unit_list[2])+int(unit_list[4])
            total_cs=int(unit_list[3])+int(unit_list[5])
    elif unit_list[0] == "TG":
        Class=unit_list[0]
        total_cl=int(unit_list[1])+int(unit_list[3][2:])
        total_cs=int(unit_list[2])+int(unit_list[4])
    else:
        Class=np.nan
        total_cl=np.nan
        total_cs=np.nan
    return pd.Series([Class, total_cl, total_cs])


# In[223]:


AP_LSEA=univariate_result[univariate_result.feature.isin(lipidomics_AP.columns)][["feature","AP_cohen","AP_pv"]]
PP_LSEA=univariate_result[univariate_result.feature.isin(lipidomics_AP.columns)][["feature","PP_cohen","PP_pv"]]
ML_LSEA=univariate_result[univariate_result.feature.isin(lipidomics_AP.columns)][["feature","ML_cohen","ML_pv"]]
AP_LSEA.rename(columns={"AP_cohen": "logFC", "feature": "Molecule"},inplace=True)
AP_LSEA[['Class', 'total_cl', 'total_cs']] = AP_LSEA['Molecule'].apply(extract_lipid_details)
AP_LSEA.to_csv(f'AP_lipid_enrichment.csv',index=False)
PP_LSEA.rename(columns={"PP_cohen": "logFC", "feature": "Molecule"},inplace=True)
PP_LSEA[['Class', 'total_cl', 'total_cs']] = PP_LSEA['Molecule'].apply(extract_lipid_details)
PP_LSEA.to_csv(f'PP_lipid_enrichment.csv',index=False)
ML_LSEA.rename(columns={"ML_cohen": "logFC", "feature": "Molecule"},inplace=True)
ML_LSEA[['Class', 'total_cl', 'total_cs']] = ML_LSEA['Molecule'].apply(extract_lipid_details)
ML_LSEA.to_csv(f'ML_lipid_enrichment.csv',index=False)


# In[345]:


AP_LSEA_result=pd.read_csv("AP_lsea_result.csv")
PP_LSEA_result=pd.read_csv("PP_lsea_result.csv")
ML_LSEA_result=pd.read_csv("ML_lsea_result.csv")


# In[98]:


significant_lsea_result=AP_LSEA_result[(AP_LSEA_result["padj"]<=0.05)].sort_values('NES',ascending=False).reset_index(drop=True)

# Set color based on sign of coefficient
significant_lsea_result['color'] = significant_lsea_result['NES'].apply(lambda x: 'red' if x > 0 else 'blue')

# Create horizontal bar plot
plt.figure(figsize=(6, 4))
sns.barplot(
    data=significant_lsea_result,
    x='set',
    y='NES',
    palette=significant_lsea_result['color'],
    # orient='h'
)
# plt.axvline(0, color='black', linewidth=0.8)  # Add vertical line at 0
plt.ylabel('Normalized\nEnrichment Score',fontsize = 14)
plt.xlabel('Lipid Set',fontsize = 14)
plt.xticks(rotation=90)
# plt.title('Diverging Coefficients by Feature')
plt.tight_layout()
plt.savefig(f'AP_lsea_result.png',format="png", dpi=300)
plt.show()


# In[99]:


significant_lsea_result=PP_LSEA_result[(PP_LSEA_result["padj"]<=0.05)].sort_values('NES',ascending=False).reset_index(drop=True)

# Set color based on sign of coefficient
significant_lsea_result['color'] = significant_lsea_result['NES'].apply(lambda x: 'red' if x > 0 else 'blue')

# Create horizontal bar plot
plt.figure(figsize=(6, 4))
sns.barplot(
    data=significant_lsea_result,
    x='set',
    y='NES',
    palette=significant_lsea_result['color'],
    # orient='h'
)
# plt.axvline(0, color='black', linewidth=0.8)  # Add vertical line at 0
plt.ylabel('Normalized\nEnrichment Score',fontsize = 14)
plt.xlabel('Lipid Set',fontsize = 14)
plt.xticks(rotation=90)
# plt.title('Diverging Coefficients by Feature')
plt.tight_layout()
plt.savefig(f'PP_lsea_result.png',format="png", dpi=300)
plt.show()


# In[100]:


significant_lsea_result=ML_LSEA_result[(ML_LSEA_result["padj"]<=0.05)].sort_values('NES',ascending=False).reset_index(drop=True)

# Set color based on sign of coefficient
significant_lsea_result['color'] = significant_lsea_result['NES'].apply(lambda x: 'red' if x > 0 else 'blue')

# Create horizontal bar plot
plt.figure(figsize=(6, 4))
sns.barplot(
    data=significant_lsea_result,
    x='set',
    y='NES',
    palette=significant_lsea_result['color'],
    # orient='h'
)
# plt.axvline(0, color='black', linewidth=0.8)  # Add vertical line at 0
plt.ylabel('Normalized\nEnrichment Score',fontsize = 14)
plt.xlabel('Lipid Set',fontsize = 14)
plt.xticks(rotation=90)
# plt.title('Diverging Coefficients by Feature')
plt.tight_layout()
plt.savefig(f'ML_lsea_result.png',format="png", dpi=300)
plt.show()


# ### overlap

# In[244]:


AP_LSEA["Time"]="AP"
PP_LSEA["Time"]="PP"
ML_LSEA["Time"]="ML"


# In[245]:


LSEA_univariate_result=pd.concat([AP_LSEA, PP_LSEA,ML_LSEA], ignore_index=True)


# In[256]:


LSEA_univariate_result_Class=LSEA_univariate_result[(LSEA_univariate_result.Class.isin(["HexCER","PC","TG"]))]
LSEA_univariate_result_cl=LSEA_univariate_result[(LSEA_univariate_result.total_cl.isin([14,33,35,70]))]


# In[278]:


plt.figure(1,figsize=[6,3])
plt.subplot(1, 2, 1)
sns.boxplot(data=LSEA_univariate_result_Class,x="Class",y="logFC",hue="Time",
            hue_order=["AP","PP","ML"],palette={"AP":'#52414c',"PP":'#7c90a0',"ML":'#b5aa9d'})
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Class",fontsize=14)
plt.ylabel("Cohen's d",fontsize = 14)
plt.axhline(y=0, color='gray', linestyle='--',zorder=0)
plt.ylim(-1.5,1.5)
for tick_label, color in zip(plt.gca().get_xticklabels(), ['blue', 'blue', 'red']):
    tick_label.set_color(color)
plt.subplot(1, 2, 2)
sns.boxplot(data=LSEA_univariate_result_cl,x="total_cl",y="logFC",hue="Time",
            hue_order=["AP","PP","ML"],palette={"AP":'#52414c',"PP":'#7c90a0',"ML":'#b5aa9d'})
plt.xticks(fontsize=12)
plt.yticks([])
plt.xlabel("Total Chain Length",fontsize=14)
plt.ylabel("",fontsize = 0)
plt.ylim(-1.5,1.5)
plt.axhline(y=0, color='gray', linestyle='--',zorder=0)
for tick_label, color in zip(plt.gca().get_xticklabels(), ['blue', 'blue', 'blue','red']):
    tick_label.set_color(color)
plt.suptitle("Effect size distribution of significant LSEA result across time")
plt.savefig(f'/home/chshu/Nima Lab/project/EPOCH/result/multiomics/graph/LSEA.png',format="png", bbox_inches='tight',dpi=300)
plt.show()
plt.close()


# # visualize CFH between cases and controls across time.

# In[328]:


CFH=pd.concat([multiomics_AP[["Case/Control","seq.4159.130"]], multiomics_PP[["Case/Control","seq.4159.130"]],multiomics_ML[["Case/Control","seq.4159.130"]]], axis=0, ignore_index=True)
CFH["Period"]=["AP"]*multiomics_AP.shape[0]+["PP"]*multiomics_PP.shape[0]+["ML"]*multiomics_ML.shape[0]
CFH.rename(columns={"seq.4159.130":"CFH"},inplace=True)


# In[344]:


from statannotations.Annotator import Annotator
from statannot import add_stat_annotation
order=["Control","Case"]
pairs=[[("AP", 'Control'), ("AP", 'Case')],
       [("PP", 'Control'), ("PP", 'Case')],
       [("ML", 'Control'), ("ML", 'Case')]]
plt.figure(figsize=[3,3])
ax=sns.boxplot(data=CFH,x="Period",y="CFH",hue="Case/Control",showmeans=True)
annotator = Annotator(ax, pairs, data=CFH,x="Period",y="CFH",hue="Case/Control",hue_order=order)
annotator.configure(test='Mann-Whitney', text_format='star', loc='inside').apply_and_annotate()
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel("Period",fontsize=14)
plt.ylabel("CFH",fontsize=14)
plt.savefig(f'/home/chshu/Nima Lab/project/EPOCH/result/multiomics/graph/CFH_difference.png',format="png", bbox_inches='tight',dpi=300)
plt.show()
plt.close()


# # visualize features in enriched pathways or sets on correlation network.

# In[324]:


correlation_network(feature_name,cn_embedding,cn_corr,cn_p,PE_ML_cohend,PE_ML_pvals_corrected,
                                ['seq.4159.130', 'seq.4876.32', 'seq.5307.12'],['seq.4159.130', 'seq.4876.32', 'seq.5307.12'],metabolomics_dict=metabolomics_dict,
                        draw_label=True,cn_size=[6,6],scale=100,file_name="Enriched_proteins_ML")


# In[ ]:


for file_name in ["Class_TG","Class_PC","Class_HexCER","total_cl_14","total_cl_33","total_cl_35","total_cl_70"]:
    lipids_highlight=ML_LSEA_result[ML_LSEA_result.set==file_name].leadingEdge.values[0].split(",")
    if file_name in ["Class_TG","total_cl_70"]:
        lipids_annotate=np.asarray(lipids_highlight)[PE_ML_cohend[[feature_name.index(x) for x in lipids_highlight]].argsort()[-10:]].tolist()
    else:
        lipids_annotate=np.asarray(lipids_highlight)[PE_ML_cohend[[feature_name.index(x) for x in lipids_highlight]].argsort()[:10]].tolist()
    correlation_network(feature_name,cn_embedding,cn_corr,cn_p,PE_ML_cohend,PE_ML_pvals_corrected,
                                lipids_highlight,lipids_annotate,metabolomics_dict=metabolomics_dict,
                        draw_label=True,cn_size=[6,6],scale=100,file_name=f"leadingedge_{file_name}_ML")


# ## metabolites

# In[332]:


# Create mode
metabolomics_info['mode'] = metabolomics_info['Mode'].str[0].map({'n': 'negative','p': 'positive'})


# In[338]:


metabolites_enrichment=univariate_result[univariate_result.feature.isin(metabolomics_AP.columns)].merge(metabolomics_info.rename(columns={"Compound":"feature","Retention.time..min.":"r.t"})[["feature","m.z","r.t","mode"]],on="feature")[["feature","m.z","r.t","mode"]]


# In[339]:


from scipy import stats
PE_AP_tscore=np.full(metabolites_enrichment.shape[0],np.nan)
PE_AP_tscorepv=np.full(metabolites_enrichment.shape[0],np.nan)
for i,feature in enumerate(metabolites_enrichment.feature.values):
    temp_df=multiomics_AP.dropna(subset=feature)
    PE_AP_tscore[i],PE_AP_tscorepv[i]=stats.ttest_ind(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)
PE_PP_tscore=np.full(metabolites_enrichment.shape[0],np.nan)
PE_PP_tscorepv=np.full(metabolites_enrichment.shape[0],np.nan)
for i,feature in enumerate(metabolites_enrichment.feature.values):
    temp_df=multiomics_PP.dropna(subset=feature)
    PE_PP_tscore[i],PE_PP_tscorepv[i]=stats.ttest_ind(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)
PE_ML_tscore=np.full(metabolites_enrichment.shape[0],np.nan)
PE_ML_tscorepv=np.full(metabolites_enrichment.shape[0],np.nan)
for i,feature in enumerate(metabolites_enrichment.feature.values):
    temp_df=multiomics_ML.dropna(subset=feature)
    PE_ML_tscore[i],PE_ML_tscorepv[i]=stats.ttest_ind(temp_df[temp_df["Case/Control"]=="Case"][feature].values,temp_df[temp_df["Case/Control"]=="Control"][feature].values)


# In[341]:


PE_AP_adjustedtscorepv = multipletests(PE_AP_tscorepv, alpha=0.05, method='fdr_bh')[1]
PE_PP_adjustedtscorepv = multipletests(PE_PP_tscorepv, alpha=0.05, method='fdr_bh')[1]
PE_ML_adjustedtscorepv = multipletests(PE_ML_tscorepv, alpha=0.05, method='fdr_bh')[1]


# In[344]:


metabolites_enrichment["p.value"]=PE_AP_adjustedtscorepv
metabolites_enrichment["t.score"]=PE_AP_tscore
metabolites_enrichment.drop("feature",axis=1).sort_values(by="p.value").to_csv(f'AP_metabolites_enrichment.csv',index=False)
metabolites_enrichment["p.value"]=PE_PP_adjustedtscorepv
metabolites_enrichment["t.score"]=PE_PP_tscore
metabolites_enrichment.drop("feature",axis=1).sort_values(by="p.value").to_csv(f'PP_metabolites_enrichment.csv',index=False)
metabolites_enrichment["p.value"]=PE_ML_adjustedtscorepv
metabolites_enrichment["t.score"]=PE_ML_tscore
metabolites_enrichment.drop("feature",axis=1).sort_values(by="p.value").to_csv(f'ML_metabolites_enrichment.csv',index=False)


# # aging clock

# ## distinguish organ-proteins between cases and controls.

# In[9]:


organ_proteins_all_info=pd.read_excel("Data/organ_aging_proteomics_list.xlsx","ST3")
organ_proteins_all_info['SeqId'] = 'seq.' + organ_proteins_all_info['SeqId'].str.replace('-', '.', regex=False)
organ_proteins=pd.read_excel("Data/organ_aging_proteomics_list.xlsx","ST5")


# ### AP

# In[ ]:


AP_organ_model_result={}
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    protein_list=organ_proteins_all_info[organ_proteins_all_info.Somamer.isin(organ_proteins[organ].values)].SeqId.tolist()
    omics_name=[f"AP_{organ}_proteins"]
    outcome_list=["PE"]
    list_df=[proteomics_AP[protein_list]]
    y_list=[proteomics_AP["Case/Control"].replace({"Case":1,"Control":0})]
    AP_test_mod_result,AP_test_result,AP_top_f=ML_cla(st_cla,XGBClassifier,list_df,y_list,outcome_list,omics_name,params={},
                  bootstrap_round=10,k=10)
    AP_organ_model_result[organ]=AP_test_mod_result


# ### PP

# In[ ]:


PP_organ_model_result={}
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    protein_list=organ_proteins_all_info[organ_proteins_all_info.Somamer.isin(organ_proteins[organ].values)].SeqId.tolist()
    omics_name=[f"PP_{organ}_proteins"]
    outcome_list=["PE"]
    list_df=[proteomics_PP[protein_list]]
    y_list=[proteomics_PP["Case/Control"].replace({"Case":1,"Control":0})]
    PP_test_mod_result,PP_test_result,PP_top_f=ML_cla(st_cla,XGBClassifier,list_df,y_list,outcome_list,omics_name,params={},
                  bootstrap_round=10,k=10)
    PP_organ_model_result[organ]=PP_test_mod_result


# ### ML

# In[ ]:


ML_organ_model_result={}
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    protein_list=organ_proteins_all_info[organ_proteins_all_info.Somamer.isin(organ_proteins[organ].values)].SeqId.tolist()
    omics_name=[f"ML_{organ}_proteins"]
    outcome_list=["PE"]
    list_df=[proteomics_ML[protein_list]]
    y_list=[proteomics_ML["Case/Control"].replace({"Case":1,"Control":0})]
    ML_test_mod_result,ML_test_result,ML_top_f=ML_cla(st_cla,XGBClassifier,list_df,y_list,outcome_list,omics_name,params={},
                  bootstrap_round=10,k=10)
    ML_organ_model_result[organ]=ML_test_mod_result


# ### AP -> ML

# In[704]:


APML_organ_model_result={}
#AP -> ML
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    protein_list=organ_proteins_all_info[organ_proteins_all_info.Somamer.isin(organ_proteins[organ].values)].SeqId.tolist()
    omics_name=[f"APML_{organ}_proteins"]
    outcome_list=["PE"]
    train_list_df=[proteomics_AP[protein_list]]
    test_list_df=[proteomics_ML[protein_list]]
    train_y_list=[proteomics_AP["Case/Control"].replace({"Case":1,"Control":0})]
    test_y_list=[proteomics_ML["Case/Control"].replace({"Case":1,"Control":0})]
    APML_test_mod_result,APML_test_result,APML_top_f=ML_cla_val(st_cla_val,XGBClassifier,
                                                     train_list_df,train_y_list,
                                                     test_list_df,test_y_list,
                                                     outcome_list,omics_name
                                                     ,params={}) 
    APML_organ_model_result[organ]=APML_test_mod_result


# ### PP -> ML

# In[705]:


PPML_organ_model_result={}
#AP -> ML
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    protein_list=organ_proteins_all_info[organ_proteins_all_info.Somamer.isin(organ_proteins[organ].values)].SeqId.tolist()
    omics_name=[f"PPML_{organ}_proteins"]
    outcome_list=["PE"]
    train_list_df=[proteomics_PP[protein_list]]
    test_list_df=[proteomics_ML[protein_list]]
    train_y_list=[proteomics_PP["Case/Control"].replace({"Case":1,"Control":0})]
    test_y_list=[proteomics_ML["Case/Control"].replace({"Case":1,"Control":0})]
    PPML_test_mod_result,PPML_test_result,PPML_top_f=ML_cla_val(st_cla_val,XGBClassifier,
                                                     train_list_df,train_y_list,
                                                     test_list_df,test_y_list,
                                                     outcome_list,omics_name
                                                     ,params={}) 
    PPML_organ_model_result[organ]=PPML_test_mod_result


# ### result

# In[714]:


#save result
AP_organ_model_result_df=proteomics_AP[["Subject ID"]]
PP_organ_model_result_df=proteomics_PP[["Subject ID"]]
ML_organ_model_result_df=proteomics_ML[["Subject ID"]]
AP_organ_model_result_df["Case/Control"]=proteomics_AP["Case/Control"]
PP_organ_model_result_df["Case/Control"]=proteomics_PP["Case/Control"]
ML_organ_model_result_df["Case/Control"]=proteomics_ML["Case/Control"]
for key, values in AP_organ_model_result.items():
    AP_organ_model_result_df[key]=values[0]
for key, values in PP_organ_model_result.items():
    PP_organ_model_result_df[key]=values[0]
for key, values in ML_organ_model_result.items():
    ML_organ_model_result_df[key]=values[0]
AP_organ_model_result_df.to_csv(f'AP_organ_model_result.csv',index=False)
PP_organ_model_result_df.to_csv(f'PP_organ_model_result.csv',index=False)
ML_organ_model_result_df.to_csv(f'ML_organ_model_result.csv',index=False)


# In[715]:


#save result
APML_organ_model_result_df=proteomics_ML[["Subject ID"]]
PPML_organ_model_result_df=proteomics_ML[["Subject ID"]]
APML_organ_model_result_df["Case/Control"]=proteomics_ML["Case/Control"]
PPML_organ_model_result_df["Case/Control"]=proteomics_ML["Case/Control"]
for key, values in APML_organ_model_result.items():
    APML_organ_model_result_df[key]=values[0]
for key, values in PPML_organ_model_result.items():
    PPML_organ_model_result_df[key]=values[0]
APML_organ_model_result_df.to_csv(f'APML_organ_model_result.csv',index=False)
PPML_organ_model_result_df.to_csv(f'PPML_organ_model_result.csv',index=False)


# In[10]:


AP_organ_model_result_df=pd.read_csv(f'AP_organ_model_result.csv')
PP_organ_model_result_df=pd.read_csv(f'PP_organ_model_result.csv')
ML_organ_model_result_df=pd.read_csv(f'ML_organ_model_result.csv')
APML_organ_model_result_df=pd.read_csv(f'APML_organ_model_result.csv')
PPML_organ_model_result_df=pd.read_csv(f'PPML_organ_model_result.csv')
directory_path=""


# In[11]:


APPPML_organ_auroc=pd.DataFrame(columns=['Time point', 'Organ', 'ROC'])
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    APPPML_organ_auroc = pd.concat([APPPML_organ_auroc, pd.DataFrame([{'Time point': 'AP', 'Organ': organ, 'ROC': roc_auc_score(AP_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, AP_organ_model_result_df[organ].values)}])], ignore_index=True)
    APPPML_organ_auroc = pd.concat([APPPML_organ_auroc, pd.DataFrame([{'Time point': 'PP', 'Organ': organ, 'ROC': roc_auc_score(PP_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, PP_organ_model_result_df[organ].values)}])], ignore_index=True)
    APPPML_organ_auroc = pd.concat([APPPML_organ_auroc, pd.DataFrame([{'Time point': 'ML', 'Organ': organ, 'ROC': roc_auc_score(ML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, ML_organ_model_result_df[organ].values)}])], ignore_index=True)


# In[31]:


#"Adipose","Immune","Brain","Pancreas" remain moderately significant in both PP and ML period.
plt.figure(figsize=(5,4))
sns.lineplot(data=APPPML_organ_auroc,x="Time point",y="ROC",hue="Organ")
plt.ylim(0,1)
plt.axhline(y=0.5, color='grey', linestyle='--',zorder=0)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel('Time point',fontsize = 16)
plt.ylabel('ROC',fontsize = 16)
plt.tight_layout()
plt.savefig(f'APPPML_organ_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[31]:


from scipy.stats import mannwhitneyu
labelcolor=[]
AP_organ_top_feature={}
plt.figure(figsize=(5,5))
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    fpr, tpr, thresholds = roc_curve(AP_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, AP_organ_model_result_df[organ].values)
    plt.plot(fpr, tpr, label=f'{organ}(AUC = {round(roc_auc_score(AP_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, AP_organ_model_result_df[organ].values),3)})')
    if mannwhitneyu(AP_organ_model_result_df[AP_organ_model_result_df["Case/Control"]=="Control"][organ].values,AP_organ_model_result_df[AP_organ_model_result_df["Case/Control"]=="Case"][organ].values,alternative="less")[1]<=.05:
        top_feature_round={}
        for i,sheet_name in enumerate(pd.ExcelFile(directory_path+"/"+f"FAA__AP_{organ}_proteins.xlsx").sheet_names):
            temp_df=pd.read_excel(directory_path+"/"+f"FAA__AP_{organ}_proteins.xlsx",sheet_name)
            if temp_df.shape[1]!=1:
                top_feature_round[i]=temp_df.iloc[:,0].tolist()
        AP_organ_top_feature[organ]=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))]
        labelcolor.append("red")
    else:
        labelcolor.append("black")
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel('False positive rate',fontsize = 16)
plt.ylabel('True positive rate',fontsize = 16)
plt.legend(loc="lower right",labelcolor=labelcolor) 
plt.tight_layout()
plt.savefig(f'AP_organ_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[33]:


labelcolor=[]
PP_organ_top_feature={}
plt.figure(figsize=(5,5))
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    fpr, tpr, thresholds = roc_curve(PP_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, PP_organ_model_result_df[organ].values)
    if mannwhitneyu(PP_organ_model_result_df[PP_organ_model_result_df["Case/Control"]=="Control"][organ].values,PP_organ_model_result_df[PP_organ_model_result_df["Case/Control"]=="Case"][organ].values,alternative="less")[1]<=.05:
        top_feature_round={}
        for i,sheet_name in enumerate(pd.ExcelFile(directory_path+"/"+f"FAA__PP_{organ}_proteins.xlsx").sheet_names):
            temp_df=pd.read_excel(directory_path+"/"+f"FAA__PP_{organ}_proteins.xlsx",sheet_name)
            if temp_df.shape[1]!=1:
                top_feature_round[i]=temp_df.iloc[:,0].tolist()
        PP_organ_top_feature[organ]=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))]
        labelcolor.append("red")
    else:
        labelcolor.append("black")
    plt.plot(fpr, tpr, label=f'{organ}(AUC={round(roc_auc_score(PP_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, PP_organ_model_result_df[organ].values),3)})')
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel('False positive rate',fontsize = 16)
plt.ylabel('True positive rate',fontsize = 16)
plt.legend(loc="lower right",labelcolor=labelcolor)
plt.tight_layout()
plt.savefig(f'PP_organ_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[34]:


labelcolor=[]
ML_organ_top_feature={}
plt.figure(figsize=(5,5))
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    fpr, tpr, thresholds = roc_curve(ML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, ML_organ_model_result_df[organ].values)
    plt.plot(fpr, tpr, label=f'{organ}(AUC = {round(roc_auc_score(ML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, ML_organ_model_result_df[organ].values),3)})')
    if mannwhitneyu(ML_organ_model_result_df[ML_organ_model_result_df["Case/Control"]=="Control"][organ].values,ML_organ_model_result_df[ML_organ_model_result_df["Case/Control"]=="Case"][organ].values,alternative="less")[1]<=.05:
        top_feature_round={}
        for i,sheet_name in enumerate(pd.ExcelFile(directory_path+"/"+f"FAA__ML_{organ}_proteins.xlsx").sheet_names):
            temp_df=pd.read_excel(directory_path+"/"+f"FAA__ML_{organ}_proteins.xlsx",sheet_name)
            if temp_df.shape[1]!=1:
                top_feature_round[i]=temp_df.iloc[:,0].tolist()
        ML_organ_top_feature[organ]=[item for item in list(top_feature_round.values())[0] if all(item in lst for lst in list(top_feature_round.values()))]
        labelcolor.append("red")
    else:
        labelcolor.append("black")
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel('False positive rate',fontsize = 16)
plt.ylabel('True positive rate',fontsize = 16)
plt.legend(loc="lower right",labelcolor=labelcolor) 
plt.tight_layout()
plt.savefig(f'ML_organ_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[48]:


AP_organ_top_feature["Adipose"]=["seq.8484.24"]
PP_organ_top_feature["Brain"]=["seq.13561.5"]


# In[32]:


labelcolor=[]
plt.figure(figsize=(5,5))
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    fpr, tpr, thresholds = roc_curve(APML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, APML_organ_model_result_df[organ].values)
    plt.plot(fpr, tpr, label=f'{organ}(AUC = {round(roc_auc_score(APML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, APML_organ_model_result_df[organ].values),3)})')
    if mannwhitneyu(APML_organ_model_result_df[APML_organ_model_result_df["Case/Control"]=="Control"][organ].values,APML_organ_model_result_df[APML_organ_model_result_df["Case/Control"]=="Case"][organ].values,alternative="less")[1]<=.05:
        labelcolor.append("black")
    else:
        labelcolor.append("black")
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel('False positive rate',fontsize = 14)
plt.ylabel('True positive rate',fontsize = 14)
plt.legend(loc="lower right",labelcolor=labelcolor) 
plt.tight_layout()
plt.savefig(f'APML_organ_model_result.png',format="png",dpi=300)
plt.show()
plt.close()


# In[33]:


labelcolor=[]
plt.figure(figsize=(5,5))
for organ in organ_proteins.drop(["Conventional"],axis=1).columns:
    fpr, tpr, thresholds = roc_curve(PPML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_organ_model_result_df[organ].values)
    # if mannwhitneyu(PP_organ_model_result_df[PP_organ_model_result_df["Case/Control"]=="Control"][organ].values,PP_organ_model_result_df[PP_organ_model_result_df["Case/Control"]=="Case"][organ].values,alternative="less")[1]<=.05:
    plt.plot(fpr, tpr, label=f'{organ}(AUC = {round(roc_auc_score(PPML_organ_model_result_df["Case/Control"].replace({"Case":1,"Control":0}).values, PPML_organ_model_result_df[organ].values),3)})')
    if mannwhitneyu(PPML_organ_model_result_df[PPML_organ_model_result_df["Case/Control"]=="Control"][organ].values,PPML_organ_model_result_df[PPML_organ_model_result_df["Case/Control"]=="Case"][organ].values,alternative="less")[1]<=.05:
        labelcolor.append("black")
    else:
        labelcolor.append("black")
plt.plot([0, 1], [0, 1], linestyle='--',color="black")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel('False positive rate',fontsize = 16)
plt.ylabel('True positive rate',fontsize = 16)
plt.legend(loc="lower right",labelcolor=labelcolor) 
plt.tight_layout()
plt.savefig(f'PPML_organ_model_result.png',format="png",dpi=300)
plt.show()
plt.close()

