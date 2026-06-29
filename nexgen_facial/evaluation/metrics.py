def metrics_at_threshold(labels, scores, threshold):
    labels=[int(x) for x in labels]; pred=[float(s)>=threshold for s in scores]
    tp=sum(p and y==1 for p,y in zip(pred,labels)); fp=sum(p and y==0 for p,y in zip(pred,labels)); tn=sum((not p) and y==0 for p,y in zip(pred,labels)); fn=sum((not p) and y==1 for p,y in zip(pred,labels))
    return {'accuracy':(tp+tn)/max(1,tp+fp+tn+fn),'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'far':fp/max(1,fp+tn),'frr':fn/max(1,fn+tp),'tar':tp/max(1,tp+fn),'tp':tp,'fp':fp,'tn':tn,'fn':fn}
