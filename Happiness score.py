# Import các thư viện cần dùng
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import linear_model
import numpy as np

# Lấy và đọc dữ liệu từ dataset (CSV file)
def getData():
    dataFile = None
    if os.path.exists('Happiness.csv'):
        print("--File được đọc thành công--", '\n')
        dataFile = pd.read_csv('Happiness.csv', skipfooter=1, engine='python')
    return dataFile

# Mô hình hồi quy tuyến tính
def linearRegressionModel(X_train, Y_train, X_test, Y_test):
    linear = linear_model.LinearRegression()
    # Thực hiện training
    linear.fit(X_train, Y_train)
    # Đánh giá model
    score_trained = linear.score(X_test, Y_test)
    print('Score của mô hình hồi quy tuyến tính:', score_trained, '\n')
    return linear

# Dự đoán chỉ số hạnh phúc từ các thuộc tính
def predict_HP_score(linear_model, attributes):
    Happiness_score = linear_model.predict([attributes])
    return Happiness_score

# Hàm main
if __name__ == "__main__":
    data = getData()
    if data is not None:
        # Chọn các thuộc tính để tính HP score
        attributes = list(
            [
                'Economy..GDP.per.Capita.',
                'Health..Life.Expectancy.',
                'Freedom',
                'Generosity',
                'Trust..Government.Corruption.',
            ]
        )
        # Score of happiness
        Y = data['Happiness.Score']
        # Attributes of happiness score
        X = data[attributes]
        
        # Chia data thành 2 phần train và test
        X_train, X_test, Y_train, Y_test = train_test_split(np.array(X), np.array(Y), test_size=0.2, random_state=42)
        
        # Huấn luyện mô hình hồi quy tuyến tính
        linear_model = linearRegressionModel(X_train, Y_train, X_test, Y_test)

        # Thuộc tính của chỉ số HP
        economy = float(input('Chỉ số kinh tế: '))
        health = float(input('Chỉ số sức khỏe: '))
        freedom = float(input('Chỉ số tự do: '))
        generosity = float(input('Chỉ số hào phóng: '))
        trust_gov = float(input('Chỉ số độ tin tưởng chính phủ: '))

        new_attributes = [economy,
                          health,
                          freedom, 
                          generosity,
                          trust_gov]


        # Dự đoán chỉ số hạnh phúc sau dự đoán
        HP_score = predict_HP_score(linear_model, new_attributes)
        print ('Chỉ số hạnh phúc dự đoán là: ', HP_score, '\n')
