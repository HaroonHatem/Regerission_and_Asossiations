# ---------------------------------------------
# مشروع عملي: Data Mining لطلاب مدرسة
# يحتوي على Regression, Association, Similarity
# ---------------------------------------------

import pandas as pd
import random
from sklearn.linear_model import LinearRegression
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 1️⃣ إنشاء البيانات
# -----------------------------

# جدول الطلاب
students = pd.DataFrame({
    'student_id': range(1, 11),  # 10 طلاب
    'age': [random.randint(12, 18) for _ in range(10)],
    'study_hours': [random.randint(1, 10) for _ in range(10)],
    'grade': [random.randint(50, 100) for _ in range(10)]  # درجة مادة الرياضيات
})

print("===== جدول الطلاب =====")
print(students)

# جدول الأنشطة
activities_list = ['Football', 'Music', 'Chess', 'Art', 'Drama']
activities_data = []
for student_id in students['student_id']:
    activities = random.sample(activities_list, random.randint(1, 3))
    activities_data.append({'student_id': student_id, 'activities': activities})

activities_df = pd.DataFrame(activities_data)
print("\n===== جدول الأنشطة =====")
print(activities_df)

# جدول الدرجات في المواد
subjects = ['Math', 'Science', 'English']
grades_data = []
for student_id in students['student_id']:
    for subject in subjects:
        grades_data.append({
            'student_id': student_id,
            'subject': subject,
            'score': random.randint(50, 100)
        })

grades_df = pd.DataFrame(grades_data)
print("\n===== جدول الدرجات =====")
print(grades_df)

# -----------------------------
# 2️⃣ Regression: التنبؤ بدرجة Math
# -----------------------------

# البيانات المستقلة (age, study_hours)
X = students[['age', 'study_hours']]
# البيانات التابعة (grade)
y = students['grade']

# إنشاء النموذج
model = LinearRegression()
model.fit(X, y)

# التنبؤ بالدرجات
students['predicted_grade'] = model.predict(X)
print("\n===== التنبؤ بدرجات الطلاب في مادة الرياضيات =====")
print(students[['student_id', 'grade', 'predicted_grade']])

# -----------------------------
# 3️⃣ Association: استخراج قواعد الارتباط بين الأنشطة
# -----------------------------

# تحويل قائمة الأنشطة إلى صيغة مناسبة
te = TransactionEncoder()
te_ary = te.fit(activities_df['activities']).transform(activities_df['activities'])
activities_encoded = pd.DataFrame(te_ary, columns=te.columns_)

# استخراج العناصر المتكررة
frequent_itemsets = apriori(activities_encoded, min_support=0.2, use_colnames=True)

# استخراج القواعد
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
print("\n===== قواعد الارتباط بين الأنشطة =====")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# -----------------------------
# 4️⃣ Similarity: حساب التشابه بين الطلاب
# -----------------------------

# تحويل جدول الدرجات إلى صيغة مصفوفة الطلاب x المواد
grades_pivot = grades_df.pivot(index='student_id', columns='subject', values='score')

# حساب التشابه الكوني
similarity_matrix = cosine_similarity(grades_pivot)

# تحويلها إلى DataFrame لسهولة القراءة
similarity_df = pd.DataFrame(similarity_matrix, index=grades_pivot.index, columns=grades_pivot.index)
print("\n===== درجة التشابه بين الطلاب (Cosine Similarity) =====")
print(similarity_df)
