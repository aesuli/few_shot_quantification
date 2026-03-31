# Few-Shot Quantification

Quantification is the task of estimating the prevalence of classes in an unlabeled population sample. 
Most quantification methods assume the availability of substantial labeled data, to learn through supervised learning a quantification model that is then used to predict prevalences of the unlabeled samples, similarly to standard classification pipelines.

This work explores *few-shot quantification*, i.e., prevalence estimation when only $n$ labeled examples per class are available, with $n\leq 10$ down to the extreme one-shot setting. 
This scenario models applications in which labeling is expensive or time-critical (e.g., monitoring the prevalence of emerging, fast-evolving phenomena), and the quantifier must be built from a handful of class representatives.

We benchmark seven well-known quantification methods in this scenario and propose five different approaches tailored to the few-shot setting. 
Experiments on binary quantification datasets show that few-shot quantification is substantially harder than the data-rich setting, indicating that few-shot quantification is a novel open problem that requires different techniques than the data-rich case.
