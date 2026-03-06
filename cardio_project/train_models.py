"""
Cardiovascular Disease Prediction — Model Training & Visualization
Run once before starting the Flask app:  python train_models.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib, json, os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, roc_auc_score)
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE, 'data', 'cardio_train.csv')
PLOTS_DIR  = os.path.join(BASE, 'static', 'images', 'plots')
MODELS_DIR = os.path.join(BASE, 'models')
os.makedirs(PLOTS_DIR,  exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Dark Theme Palette ─────────────────────────────────────────────────────────
DARK_BG = '#0d1117'; CARD_BG = '#161b22'
A1='#58a6ff'; A2='#f78166'; A3='#3fb950'; A4='#d2a8ff'; A5='#ffa657'
TEXT='#e6edf3'; GRID='#21262d'
COLORS = [A1,A2,A3,A4,A5]

def style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD_BG)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    for s in ['bottom','left']: ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
    if title:  ax.set_title(title, color=TEXT, fontsize=12, fontweight='bold', pad=10)
    if xlabel: ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    if ylabel: ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)

def savefig(fig, name):
    fig.savefig(os.path.join(PLOTS_DIR, name), dpi=130,
                bbox_inches='tight', facecolor=DARK_BG, edgecolor='none')
    plt.close(fig)
    print(f'  ✓  {name}')

# ══════════════════════════════════════════════════════════════════════════════
print('\n╔══════════════════════════════════════════════════╗')
print('║  CARDIOVASCULAR DISEASE — MODEL TRAINING         ║')
print('╚══════════════════════════════════════════════════╝\n')

# ── 1. Load & Pre-process ─────────────────────────────────────────────────────
print('▶ Step 1 — Pre-processing …')
df = pd.read_csv(DATA_PATH, sep=';')
print(f'  Raw shape : {df.shape}')

df['age'] = (df['age'] / 365.25).round(1)
df.drop(columns=['id'], inplace=True)

# Remove physiological outliers
df = df[(df['ap_hi']  >=  80) & (df['ap_hi']  <= 250)]
df = df[(df['ap_lo']  >=  40) & (df['ap_lo']  <= 200)]
df = df[(df['height'] >= 140) & (df['height'] <= 210)]
df = df[(df['weight'] >=  30) & (df['weight'] <= 200)]
df = df[df['ap_hi'] > df['ap_lo']]

df['bmi'] = (df['weight'] / (df['height']/100)**2).round(1)

print(f'  Clean shape: {df.shape}')
print(f'  Target split: {dict(df["cardio"].value_counts())}')

TARGET       = 'cardio'
feature_cols = [c for c in df.columns if c != TARGET]
X = df[feature_cols]; y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xts = scaler.transform(X_test)

joblib.dump(scaler,       os.path.join(MODELS_DIR, 'scaler.pkl'))
joblib.dump(feature_cols, os.path.join(MODELS_DIR, 'feature_cols.pkl'))
print('  Scaler saved.\n')

# ── 2. EDA Plots ───────────────────────────────────────────────────────────────
print('▶ Step 2 — EDA Visualizations …')

# P1 — Target distribution
fig, axes = plt.subplots(1,2, figsize=(12,5)); fig.patch.set_facecolor(DARK_BG)
cnt = y.value_counts()
bars = axes[0].bar(['No CVD','CVD'], cnt.values, color=[A3,A2],
                   edgecolor=DARK_BG, linewidth=1.5, width=0.5)
for b,v in zip(bars, cnt.values):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+150,
                 f'{v:,}', ha='center', color=TEXT, fontweight='bold', fontsize=11)
style_ax(axes[0],'Target Distribution','Condition','Patient Count')
axes[0].set_ylim(0, cnt.max()*1.15)
w,tx,atx = axes[1].pie(cnt.values, labels=['No CVD','CVD'],
    colors=[A3,A2], autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor=DARK_BG, linewidth=2.5))
for t in tx: t.set_color(TEXT); t.set_fontsize(11)
for a in atx: a.set_color(DARK_BG); a.set_fontweight('bold')
axes[1].set_facecolor(DARK_BG)
axes[1].set_title('CVD Prevalence', color=TEXT, fontsize=12, fontweight='bold')
plt.tight_layout(pad=2); savefig(fig,'plot_01_target_distribution.png')

# P2 — Age distribution
fig, ax = plt.subplots(figsize=(11,5)); fig.patch.set_facecolor(DARK_BG)
for lbl,col,nm in [(0,A3,'No CVD'),(1,A2,'CVD')]:
    ax.hist(df[y==lbl]['age'], bins=35, alpha=0.75, color=col,
            edgecolor=DARK_BG, label=f'{nm} (n={int((y==lbl).sum()):,})', linewidth=0.4)
style_ax(ax,'Age Distribution by CVD Status','Age (years)','Count')
ax.legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=10)
plt.tight_layout(); savefig(fig,'plot_02_age_distribution.png')

# P3 — Gender & Glucose
fig, axes = plt.subplots(1,2, figsize=(13,5)); fig.patch.set_facecolor(DARK_BG)
gd = df.groupby(['gender',y])[TARGET].count().unstack()
gd.index=['Female','Male']; gd.columns=['No CVD','CVD']
gd.plot(kind='bar', ax=axes[0], color=[A3,A2], edgecolor=DARK_BG, rot=0, width=0.55)
style_ax(axes[0],'CVD by Gender','Gender','Count')
axes[0].legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT)
ch = df.groupby(['cholesterol',y])[TARGET].count().unstack()
ch.index=['Normal','Above Normal','Well Above']; ch.columns=['No CVD','CVD']
ch.plot(kind='bar', ax=axes[1], color=[A3,A2], edgecolor=DARK_BG, rot=0, width=0.55)
style_ax(axes[1],'CVD by Cholesterol Level','Cholesterol','Count')
axes[1].legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT)
plt.tight_layout(); savefig(fig,'plot_03_gender_cholesterol.png')

# P4 — Lifestyle factors
fig, axes = plt.subplots(1,3, figsize=(14,5)); fig.patch.set_facecolor(DARK_BG)
for i,(feat,title,xlabels) in enumerate([
    ('smoke','Smoking',['Non-smoker','Smoker']),
    ('alco','Alcohol',['No Alcohol','Drinks']),
    ('active','Physical Activity',['Inactive','Active'])]):
    d = df.groupby([feat,y])[TARGET].count().unstack()
    d.columns=['No CVD','CVD']; d.index=xlabels[:len(d)]
    d.plot(kind='bar', ax=axes[i], color=[A3,A2], edgecolor=DARK_BG, rot=0, width=0.6)
    style_ax(axes[i],f'CVD by {title}',title,'Count')
    axes[i].legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
plt.suptitle('Lifestyle Factors vs CVD', color=TEXT, fontsize=14, fontweight='bold')
plt.tight_layout(); savefig(fig,'plot_04_lifestyle_factors.png')

# P5 — Numerical distributions
num_feats = ['age','height','weight','ap_hi','ap_lo','bmi']
fig, axes = plt.subplots(2,3, figsize=(15,8)); fig.patch.set_facecolor(DARK_BG)
axes = axes.flatten()
for i,feat in enumerate(num_feats):
    for lbl,col,nm in [(0,A1,'No CVD'),(1,A2,'CVD')]:
        axes[i].hist(df[y==lbl][feat], bins=30, alpha=0.7,
                     color=col, edgecolor=DARK_BG, label=nm, linewidth=0.4)
    style_ax(axes[i],feat.upper(),'Value','Frequency')
    axes[i].legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
plt.suptitle('Numerical Feature Distributions', color=TEXT, fontsize=14, fontweight='bold')
plt.tight_layout(); savefig(fig,'plot_05_feature_distributions.png')

# P6 — Box plots
fig, axes = plt.subplots(1,4, figsize=(16,5)); fig.patch.set_facecolor(DARK_BG)
for i,feat in enumerate(['age','ap_hi','ap_lo','bmi']):
    d0=df[y==0][feat]; d1=df[y==1][feat]
    bp = axes[i].boxplot([d0,d1], patch_artist=True,
         medianprops=dict(color=TEXT,linewidth=2),
         whiskerprops=dict(color=TEXT), capprops=dict(color=TEXT),
         flierprops=dict(markerfacecolor=A5,marker='o',markersize=2,alpha=0.3))
    bp['boxes'][0].set_facecolor(A3+'99'); bp['boxes'][1].set_facecolor(A2+'99')
    axes[i].set_xticklabels(['No CVD','CVD'], color=TEXT, fontsize=9)
    style_ax(axes[i], feat.upper(),'',feat)
plt.suptitle('Box Plot Comparison', color=TEXT, fontsize=14, fontweight='bold')
plt.tight_layout(); savefig(fig,'plot_06_boxplots.png')

# P7 — Correlation heatmap
fig, ax = plt.subplots(figsize=(13,11)); fig.patch.set_facecolor(DARK_BG)
corr = df.corr()
mask = np.triu(np.ones_like(corr,dtype=bool))
cmap = sns.diverging_palette(220,20,as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
            annot=True, fmt='.2f', linewidths=0.5, linecolor=DARK_BG,
            annot_kws={'size':8,'color':TEXT}, ax=ax, cbar_kws={'shrink':0.8})
ax.set_facecolor(DARK_BG); ax.tick_params(colors=TEXT, labelsize=9)
ax.set_title('Correlation Matrix — All Features', color=TEXT, fontsize=14, fontweight='bold', pad=15)
ax.collections[0].colorbar.ax.tick_params(colors=TEXT)
plt.tight_layout(); savefig(fig,'plot_07_correlation_heatmap.png')

# P8 — Feature correlation with target
fig, ax = plt.subplots(figsize=(10,6)); fig.patch.set_facecolor(DARK_BG)
tc = df.corr()['cardio'].drop('cardio').sort_values()
cols_bar = [A2 if v<0 else A1 for v in tc.values]
ax.barh(tc.index, tc.values, color=cols_bar, edgecolor=DARK_BG, height=0.65)
ax.axvline(0, color=TEXT, linewidth=0.8, alpha=0.5)
style_ax(ax,'Feature Correlation with CVD Target','Pearson r','')
ax.legend(handles=[mpatches.Patch(color=A2,label='Negative'),
                   mpatches.Patch(color=A1,label='Positive')],
          facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT)
for i,(v,n) in enumerate(zip(tc.values,tc.index)):
    ax.text(v+(0.003 if v>=0 else -0.003),i,f'{v:.3f}',
            va='center',ha='left' if v>=0 else 'right',color=TEXT,fontsize=8)
plt.tight_layout(); savefig(fig,'plot_08_feature_target_corr.png')

# P9 — BP scatter
fig, ax = plt.subplots(figsize=(9,6)); fig.patch.set_facecolor(DARK_BG)
samp = df.sample(4000,random_state=42); ys = y.loc[samp.index]
for lbl,col,nm in [(0,A3,'No CVD'),(1,A2,'CVD')]:
    s=samp[ys==lbl]
    ax.scatter(s['ap_hi'],s['ap_lo'],c=col,s=12,alpha=0.45,edgecolors='none',label=nm)
style_ax(ax,'Systolic vs Diastolic BP','Systolic (ap_hi)','Diastolic (ap_lo)')
ax.legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT)
plt.tight_layout(); savefig(fig,'plot_09_bp_scatter.png')

# P10 — Age vs BMI
fig, ax = plt.subplots(figsize=(9,6)); fig.patch.set_facecolor(DARK_BG)
samp2=df.sample(4000,random_state=1); ys2=y.loc[samp2.index]
for lbl,col,nm in [(0,A1,'No CVD'),(1,A2,'CVD')]:
    s=samp2[ys2==lbl]
    ax.scatter(s['age'],s['bmi'],c=col,s=12,alpha=0.45,edgecolors='none',label=nm)
style_ax(ax,'Age vs BMI','Age (years)','BMI')
ax.legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT)
plt.tight_layout(); savefig(fig,'plot_10_age_bmi_scatter.png')

# ── 3. Train Models ───────────────────────────────────────────────────────────
print('\n▶ Step 3 — Training ML Models …\n')

# Use a representative sample for speed (still 50k rows)
sample_idx = np.random.RandomState(42).choice(len(Xtr), min(15000,len(Xtr)), replace=False)
Xtr_s = Xtr[sample_idx]
ytr_s = y_train.iloc[sample_idx]

models_def = {
    'SVM': LinearSVC(max_iter=3000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=42)
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
results = {}

for name, model in models_def.items():
    print(f'  Training {name} …', end=' ', flush=True)

    model.fit(Xtr_s, ytr_s)

    yp = model.predict(Xts)

    # Handle models without predict_proba
    if hasattr(model, "predict_proba"):
        yprob = model.predict_proba(Xts)[:,1]
    else:
        yprob = model.decision_function(Xts)

    acc   = accuracy_score(y_test, yp)*100
    cv_sc = cross_val_score(model, Xtr_s, ytr_s, cv=cv, scoring='accuracy')*100
    auc   = roc_auc_score(y_test, yprob)*100

    rep = classification_report(y_test, yp, output_dict=True)
    cm  = confusion_matrix(y_test, yp)
    fpr, tpr, _ = roc_curve(y_test, yprob)

    results[name] = dict(
        model=model,
        accuracy=round(acc,2),
        cv_mean=round(cv_sc.mean(),2),
        cv_std=round(cv_sc.std(),2),
        roc_auc=round(auc,2),
        precision=round(rep['1']['precision']*100,2),
        recall=round(rep['1']['recall']*100,2),
        f1=round(rep['1']['f1-score']*100,2),
        cm=cm.tolist(),
        fpr=fpr[::10].tolist(),
        tpr=tpr[::10].tolist()
    )

    print(f'Acc={acc:.2f}%  CV={cv_sc.mean():.2f}±{cv_sc.std():.2f}%  AUC={auc:.2f}%')

best_name  = max(results, key=lambda k: results[k]['accuracy'])
best_model = results[best_name]['model']
print(f'\n  ★  Best → {best_name}  ({results[best_name]["accuracy"]}%)')

for name,res in results.items():
    joblib.dump(res['model'], os.path.join(MODELS_DIR, f'{name.replace(" ","_").lower()}.pkl'))
joblib.dump(best_model, os.path.join(MODELS_DIR,'best_model.pkl'))
joblib.dump(best_name,  os.path.join(MODELS_DIR,'best_model_name.pkl'))

json_results = {k:{kk:vv for kk,vv in v.items() if kk!='model'} for k,v in results.items()}
with open(os.path.join(BASE,'static','model_results.json'),'w') as f:
    json.dump(json_results, f, indent=2)
print('  JSON results saved.')

# ── 4. Performance Plots ──────────────────────────────────────────────────────
print('\n▶ Step 4 — Performance Plots …')

names = list(results.keys()); short=['SVM','KNN','DT','LR','RF']
accs  =[results[m]['accuracy']  for m in names]
cvs   =[results[m]['cv_mean']   for m in names]
aucs  =[results[m]['roc_auc']   for m in names]
precs =[results[m]['precision'] for m in names]
recs  =[results[m]['recall']    for m in names]
f1s   =[results[m]['f1']        for m in names]

# P11 — Accuracy bar
fig,ax=plt.subplots(figsize=(11,6)); fig.patch.set_facecolor(DARK_BG)
x=np.arange(len(short)); w=0.35
b1=ax.bar(x-w/2,accs,w,label='Test Acc', color=A1,edgecolor=DARK_BG)
b2=ax.bar(x+w/2,cvs, w,label='CV Acc',   color=A4,edgecolor=DARK_BG)
for b in list(b1)+list(b2):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f'{b.get_height():.1f}', ha='center', color=TEXT, fontsize=8, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(short,color=TEXT)
ax.set_ylim(0,115)
style_ax(ax,'Model Accuracy Comparison','Algorithm','Accuracy (%)')
ax.legend(facecolor=CARD_BG,edgecolor=GRID,labelcolor=TEXT)
bi=accs.index(max(accs)); ax.get_xticklabels()[bi].set_color(A5); ax.get_xticklabels()[bi].set_fontweight('bold')
plt.tight_layout(); savefig(fig,'plot_11_accuracy_comparison.png')

# P12 — ROC curves
fig,ax=plt.subplots(figsize=(9,7)); fig.patch.set_facecolor(DARK_BG)
for (name,res),col in zip(results.items(),COLORS):
    ax.plot(res['fpr'],res['tpr'],color=col,linewidth=2,
            label=f'{name}  (AUC={res["roc_auc"]:.1f}%)')
ax.plot([0,1],[0,1],color=TEXT,linewidth=1,linestyle='--',alpha=0.4,label='Random')
style_ax(ax,'ROC Curves — All Models','False Positive Rate','True Positive Rate')
ax.legend(facecolor=CARD_BG,edgecolor=GRID,labelcolor=TEXT,fontsize=9)
plt.tight_layout(); savefig(fig,'plot_12_roc_curves.png')

# P13 — Confusion matrices
fig,axes=plt.subplots(1,5,figsize=(22,4)); fig.patch.set_facecolor(DARK_BG)
for ax,(name,res),sn in zip(axes,results.items(),short):
    cm=np.array(res['cm'])
    sns.heatmap(cm,annot=True,fmt='d',ax=ax,
                cmap=sns.light_palette(A1,as_cmap=True),
                linewidths=1,linecolor=DARK_BG,
                annot_kws={'size':12,'weight':'bold','color':DARK_BG})
    ax.set_facecolor(CARD_BG); ax.set_title(sn,color=TEXT,fontsize=11,fontweight='bold')
    ax.set_xlabel('Predicted',color=TEXT,fontsize=9); ax.set_ylabel('Actual',color=TEXT,fontsize=9)
    ax.tick_params(colors=TEXT)
    ax.set_xticklabels(['No CVD','CVD'],color=TEXT,fontsize=8)
    ax.set_yticklabels(['No CVD','CVD'],color=TEXT,fontsize=8,rotation=0)
plt.suptitle('Confusion Matrices — All Models', color=TEXT, fontsize=14, fontweight='bold', y=1.03)
plt.tight_layout(); savefig(fig,'plot_13_confusion_matrices.png')

# P14 — Precision / Recall / F1
fig,ax=plt.subplots(figsize=(11,6)); fig.patch.set_facecolor(DARK_BG)
x=np.arange(len(short)); w=0.25
ax.bar(x-w, precs,w,label='Precision',color=A3,edgecolor=DARK_BG)
ax.bar(x,   recs, w,label='Recall',   color=A2,edgecolor=DARK_BG)
ax.bar(x+w, f1s,  w,label='F1-Score', color=A1,edgecolor=DARK_BG)
ax.set_xticks(x); ax.set_xticklabels(short,color=TEXT); ax.set_ylim(0,115)
style_ax(ax,'Precision / Recall / F1 Comparison','Algorithm','Score (%)')
ax.legend(facecolor=CARD_BG,edgecolor=GRID,labelcolor=TEXT)
plt.tight_layout(); savefig(fig,'plot_14_precision_recall_f1.png')

# P15 — Feature importance (RF)
fig,ax=plt.subplots(figsize=(10,6)); fig.patch.set_facecolor(DARK_BG)
rf = results['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
cb = [A2 if v>=imp.median() else A1 for v in imp.values]
ax.barh(imp.index, imp.values, color=cb, edgecolor=DARK_BG, height=0.65)
style_ax(ax,'Feature Importances (Random Forest)','Importance Score','')
for i,v in enumerate(imp.values):
    ax.text(v+0.002,i,f'{v:.4f}',va='center',color=TEXT,fontsize=8)
plt.tight_layout(); savefig(fig,'plot_15_feature_importance.png')

# P16 — Radar chart
fig,ax=plt.subplots(figsize=(8,8),subplot_kw=dict(polar=True)); fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)
mlabels=['Accuracy','CV Acc','AUC','Precision','Recall','F1']
N=len(mlabels); angles=np.linspace(0,2*np.pi,N,endpoint=False).tolist(); angles+=angles[:1]
for (name,res),col in zip(results.items(),COLORS):
    vals=[res['accuracy'],res['cv_mean'],res['roc_auc'],res['precision'],res['recall'],res['f1']]
    norm=[(v-60)/40*100 for v in vals]; norm+=norm[:1]
    ax.plot(angles,norm,color=col,linewidth=2,label=name)
    ax.fill(angles,norm,color=col,alpha=0.08)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(mlabels,color=TEXT,fontsize=10)
ax.set_yticklabels([]); ax.tick_params(colors=TEXT)
ax.spines['polar'].set_color(GRID); ax.grid(color=GRID,linewidth=0.5)
ax.set_title('Radar: All Models (60–100 % range)', color=TEXT, fontsize=12, fontweight='bold', pad=20)
ax.legend(facecolor=CARD_BG,edgecolor=GRID,labelcolor=TEXT,
          loc='upper right',bbox_to_anchor=(1.35,1.15),fontsize=9)
plt.tight_layout(); savefig(fig,'plot_16_radar_chart.png')

print('\n╔══════════════════════════════════════════════════╗')
print(f'║  DONE!  Best model → {best_name:<26}║')
print('╚══════════════════════════════════════════════════╝')
print('\n  → Run:  python app.py\n')
