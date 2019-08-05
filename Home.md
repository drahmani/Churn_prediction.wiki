```_**Overview of model code.**_```

1.** Data loading and preprocessing**
		filled in NaN’s
		examined histograms
		inferred 11 missing values for total charges that could be re-calculated from data.

2. **Data encoding**
	Converted target to 1-hot encoding → [0,1]
	Build numeric columns
	Build categorical feature columns – 1-hot encoding (there will be no collisions in the hash 		bucket as the # unique categories is quite small).
	Split data into test and train
	Create input functions which will be passed to the estimators.

3. **Linear classifier (logistic regression)**
	Result looks ok for a first attempt, second class is not being classified well [242 192] as the 	data is unbalanced (many more category 0 than 1 – will do balancing later on). This is the 	baseline.  C=[1218 109][242 192]

4. **DNN classifier.**
	First needed to figure out a rough size for the network layers. We have 19 features, 2 classes 	so a first guess would be a simple network. I tried the following combinations but omit the 	details for brevity. (regularization will be attempted later).
		10x4 [layer 1 x layer2]. Confusion matrix row for class 2 is awful.
		4x10 . Attempt a choke point in first layer – problem remains.
		30x10 . Attempt a more complex network perhaps the network was underfitting – 			problem remains.
		64x32 . This is really as complex as the network should be allowed. Worse again – 			the network is overfitting now.
		4x2 . Everyone classified in class 1 – network is unable to draw a plane of 				separability.
		4x4 . Much better.
		6x4 . Better again – here is roughly where the complexity matches the problem.
		8x6. C = [984 343][80 354]

5. **Introduce regularisation.**
	Linear model with L1 (abs value of the parameters – encourages sparse parameter set as will 		drive some to 0) & L2 regularisation (squared parameters). Slight improvement.
		C = [1142 185][196 238]
	DNN with regularisation.
		Note: sometimes over-regularising can cause the forecast accuracy to degrade if the 		regularization weights are too high. Results seem to be worse, weakening the L2 			term. C= [1153 174][186 248]

6. **Feature engineering.**
	Created
		i) cross term of [onlinesecurity, onelinebackup and device protection.]
		ii) Bucketised tenure into intervals [6,12,18,24,36,48,60,80]
	Linear classifier (no regularisation) result: C = [1073 254][133 301]
		Trying buckets of 6 months, 1 year, 2 years, 2+ i.e. [6,12,24]
	Linear classifier (no regularisation) result: C = [1076 251][139 295]  - more or less the same.
	Linear classifier (+ regularisation) result: C = [1013 314][112 322] – much better for 		class 2. compare to C = [1142 185][196 238] without buckets => better for class 2 		but we lose on class 1 but its preferable as its more balanced.

 
7. **Balancing data set.**
	Its likely the end result of this model are customer calls made to people likely to churn. 	Ringing someone unlikely to churn incurs a smaller cost than missing someone that 	actually churns => the cost of two types of errors are not equal. Errors in class 2 cost far 	more than in class 1 => bias the number of samples to reflect this.
 	
	Rebalanced the data using ROS(RandomOverSampler) resulting in a new resampled data set 	with [3847 3847] examples from each class. Note the test set is left untouched.

	Linear (no reg) C = [375 952][27 407] => we will catch most of the people likely to churn ut 	ring ~1000 who won’t – not good result.

	Linear (+ reg) C = [1177 150][200 234] => we will miss ½  the people likely to churn – not 	good result.

	DNN (+reg) C =[1163 163][186 248] => Not that different from the unbalanced data set! 	Not a good result we will miss ~2/5 of the churners.

8.** Kernel model estimates.**
	Given that initial analysis showing that neither the linear nor the deep neural network show	significantly different results lets try a model which places a medium level of 	assumptions on the data (a linear model places the maximum number of assumptions, the 	DNN places none).  A kernel model still assumes linearity but in a higher dimensional space.

	Note: code for kernel estimator is in churn_2.ipynb

	The model uses rebalancing & regularisation.

	C = [915 412][74 360]
	This is a much better result – we identify most of the churners but only 400 non-churners 	would be called
	
9. _`**Results summary**`_
	Below we show three graphs comparing the accuracy, F1 Score and specifically the number of false positives for class 1 (churners) as this is the only class we care about. The aim is to achieve a high true positive for class 1 balanced against the desire to have a low false positive.

Based on the assumption that we will be using the classifier to make customer calls the DNN without regularisation or balancing appears to give the best trade-off in the models tested. The kernel model gives a slightly better identification of the true positives but with a corresponding increase in false positives. With more investigation the DNN could be tuned appropriately with regularisation and balancing to obtain a better result (the models attempted probably had a regularisation parameter set too high).

Alternative models such as an SVM, boosted gradient trees and ensembles (averaging over several model predictions) were not tested but are the next directions for investigation.



Figure 1. Accuracy



Figure 2. F1 Score.



Figure 3. False positive and true positives for Class 1 (churners).
		 
