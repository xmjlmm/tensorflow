import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_and_preprocess_image(image_path):
    """加载并预处理图片"""
    if not os.path.exists(image_path):
        print(f"错误：图片文件不存在 - {image_path}")
        return None
    
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图片 {image_path}")
        return None
    
    # 显示原始图片
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('原始成绩表格图片')
    plt.axis('off')
    plt.show()
    
    return img

def improved_preprocessing(img):
    """改进的预处理：专门处理学生成绩表格"""
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 自适应阈值二值化
    binary = cv2.adaptiveThreshold(gray, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 15, 8)
    
    # 形态学操作去除噪点
    kernel = np.ones((1, 1), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # 显示处理结果
    plt.figure(figsize=(12, 8))
    plt.subplot(1, 2, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('灰度图片')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(binary, cmap='gray')
    plt.title('二值化图片')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    return gray, binary

def detect_table_structure(binary_img):
    """检测表格结构"""
    # 检测水平线
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    horizontal_lines = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    
    # 检测垂直线
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    vertical_lines = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
    
    # 合并表格线
    table_structure = cv2.bitwise_or(horizontal_lines, vertical_lines)
    
    # 显示表格结构
    plt.figure(figsize=(12, 8))
    plt.imshow(table_structure, cmap='gray')
    plt.title('检测到的表格结构')
    plt.axis('off')
    plt.show()
    
    return table_structure

def extract_table_cells_improved(binary_img, table_structure):
    """改进的表格单元格提取"""
    # 从原始二值图中去除表格线
    no_lines = cv2.subtract(binary_img, table_structure)
    
    # 查找轮廓
    contours, _ = cv2.findContours(no_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cells = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # 设置合理的面积范围
        if 20 < area < 10000:
            x, y, w, h = cv2.boundingRect(contour)
            
            # 过滤条件：排除太宽或太高的区域
            if 0.1 < w/h < 10.0 and w > 5 and h > 5:
                cells.append((x, y, w, h))
    
    print(f"初步找到 {len(cells)} 个候选区域")
    
    # 进一步过滤：移除重叠的单元格
    filtered_cells = []
    for i, (x1, y1, w1, h1) in enumerate(cells):
        overlap = False
        for j, (x2, y2, w2, h2) in enumerate(cells):
            if i != j:
                # 计算重叠面积
                x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                if x_overlap * y_overlap > 0.5 * w1 * h1:
                    overlap = True
                    break
        if not overlap:
            filtered_cells.append((x1, y1, w1, h1))
    
    print(f"过滤后得到 {len(filtered_cells)} 个单元格")
    return filtered_cells, no_lines

def extract_and_clean_digit(cell_img, cell_idx):
    """提取并清理单个数字"""
    if len(cell_img.shape) == 3:
        cell_gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    else:
        cell_gray = cell_img
    
    # 自适应阈值
    binary = cv2.adaptiveThreshold(cell_gray, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digits = []
    
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < 10:  # 过滤太小的区域
            continue
        
        x, y, w, h = cv2.boundingRect(contour)
        
        # 过滤条件：确保是合理的数字大小
        if w < 5 or h < 5 or w > 50 or h > 50:
            continue
        
        # 提取数字区域
        digit_roi = binary[y:y+h, x:x+w]
        
        # 去除噪点
        kernel = np.ones((1, 1), np.uint8)
        cleaned = cv2.morphologyEx(digit_roi, cv2.MORPH_OPEN, kernel)
        
        # 确保是数字形状
        if np.sum(cleaned) < 50:  # 排除大部分是空白的区域
            continue
        
        digits.append({
            'digit_img': cleaned,
            'position_in_cell': (x, y, w, h)
        })
    
    return digits

def preprocess_digit_for_model(digit_img):
    """将单个数字预处理为MNIST格式"""
    # 确保是二值图
    if len(digit_img.shape) == 3:
        digit_img = cv2.cvtColor(digit_img, cv2.COLOR_BGR2GRAY)
    
    # 缩放到合适大小
    h, w = digit_img.shape
    size = max(w, h)
    
    # 创建一个正方形背景
    square = np.zeros((size, size), dtype=np.uint8)
    
    # 将数字放在中心
    x_offset = (size - w) // 2
    y_offset = (size - h) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = digit_img
    
    # 缩放到20x20
    resized = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
    
    # 在四周添加边框，变为28x28
    bordered = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - 20) // 2
    y_offset = (28 - 20) // 2
    bordered[y_offset:y_offset+20, x_offset:x_offset+20] = resized
    
    # 归一化
    normalized = bordered.astype('float32') / 255.0
    normalized = normalized.reshape(1, 28, 28, 1)
    
    return normalized, bordered

def create_simple_cnn_model():
    """创建一个简单但有效的CNN模型"""
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_robust_model():
    """训练一个鲁棒的手写数字识别模型"""
    # 加载MNIST数据集
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # 数据预处理
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    # 数据增强
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    datagen.fit(x_train)
    
    # 创建模型
    model = create_simple_cnn_model()
    
    # 回调函数
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=0.00001)
    ]
    
    print("训练手写数字识别模型...")
    model.summary()
    
    # 训练模型
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=128),
        epochs=50,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    # 评估模型
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"模型测试准确率: {test_acc:.4f}")
    
    # 绘制训练历史
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率')
    plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.title('模型准确率')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return model

def recognize_digits_with_verification(image_path):
    """改进的数字识别，包含验证机制"""
    # 加载图片
    img = load_and_preprocess_image(image_path)
    if img is None:
        return None
    
    # 预处理
    gray, binary = improved_preprocessing(img)
    
    # 检测表格结构
    table_structure = detect_table_structure(binary)
    
    # 提取单元格
    cells, no_lines = extract_table_cells_improved(binary, table_structure)
    
    if not cells:
        print("未检测到有效单元格")
        return None
    
    # 对单元格排序（按行、按列）
    cells.sort(key=lambda cell: (cell[1] // 20, cell[0]))
    
    # 训练或加载模型
    print("\n训练/加载手写数字识别模型...")
    try:
        model = tf.keras.models.load_model('best_digit_model.h5')
        print("加载预训练模型成功")
    except:
        print("训练新模型...")
        model = train_robust_model()
        model.save('best_digit_model.h5')
    
    # 处理每个单元格
    results = []
    
    for cell_idx, (x, y, w, h) in enumerate(cells):
        try:
            # 提取单元格图像
            cell_img = img[y:y+h, x:x+w]
            
            # 提取数字
            digits_data = extract_and_clean_digit(cell_img, cell_idx)
            
            if digits_data:
                # 按x坐标排序
                digits_data.sort(key=lambda d: d['position_in_cell'][0])
                
                cell_numbers = []
                digit_confidence = []
                
                for i, digit_data in enumerate(digits_data):
                    # 预处理为MNIST格式
                    preprocessed, digit_display = preprocess_digit_for_model(digit_data['digit_img'])
                    
                    # 使用模型预测
                    prediction = model.predict(preprocessed, verbose=0)
                    predicted_digit = np.argmax(prediction[0])
                    confidence = np.max(prediction[0])
                    
                    # 置信度阈值
                    if confidence > 0.7:
                        cell_numbers.append(str(predicted_digit))
                        digit_confidence.append(confidence)
                
                if cell_numbers:
                    # 合并数字
                    combined_number = ''.join(cell_numbers)
                    avg_confidence = np.mean(digit_confidence) if digit_confidence else 0
                    
                    results.append({
                        'cell_index': cell_idx + 1,
                        'position': f"({x}, {y})",
                        'size': f"{w}x{h}",
                        'numbers': combined_number,
                        'digit_count': len(cell_numbers),
                        'confidence': f"{avg_confidence:.4f}",
                        'coordinates': f"({x}, {y}, {w}, {h})"
                    })
                    
                    print(f"单元格 {cell_idx+1}: 识别为 {combined_number} ({len(cell_numbers)}位数字, 置信度: {avg_confidence:.4f})")
                else:
                    results.append({
                        'cell_index': cell_idx + 1,
                        'position': f"({x}, {y})",
                        'size': f"{w}x{h}",
                        'numbers': '',
                        'digit_count': 0,
                        'confidence': '0.0000',
                        'coordinates': f"({x}, {y}, {w}, {h})"
                    })
            else:
                results.append({
                    'cell_index': cell_idx + 1,
                    'position': f"({x}, {y})",
                    'size': f"{w}x{h}",
                    'numbers': '',
                    'digit_count': 0,
                    'confidence': '0.0000',
                    'coordinates': f"({x}, {y}, {w}, {h})"
                })
                
        except Exception as e:
            print(f"处理单元格 {cell_idx+1} 时出错: {str(e)}")
            continue
    
    return results, img, cells

def visualize_results_with_cells(img, cells, results):
    """可视化结果"""
    result_img = img.copy()
    
    # 绘制单元格边框
    for i, (x, y, w, h) in enumerate(cells):
        # 查找这个单元格的结果
        cell_result = None
        for result in results:
            if result['cell_index'] == i + 1:
                cell_result = result
                break
        
        # 绘制边框
        if cell_result and cell_result['numbers']:
            color = (0, 255, 0)  # 绿色：有数字
            # 显示识别结果
            cv2.putText(result_img, cell_result['numbers'], 
                       (x + 5, y + h - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            color = (0, 0, 255)  # 红色：无数字
        
        cv2.rectangle(result_img, (x, y), (x + w, y + h), color, 2)
        
        # 显示单元格编号
        cv2.putText(result_img, str(i + 1), (x + 5, y + 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # 显示结果
    plt.figure(figsize=(15, 10))
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.title('手写数字识别结果')
    plt.axis('off')
    plt.show()
    
    # 显示前20个单元格的详细情况
    if results:
        print("\n前20个单元格的详细情况:")
        print("-" * 80)
        for i, result in enumerate(results[:20], 1):
            if result['numbers']:
                print(f"{i:2d}. 单元格 {result['cell_index']:3d} | "
                      f"位置: {result['position']:12s} | "
                      f"数字: {result['numbers']:8s} | "
                      f"位数: {result['digit_count']} | "
                      f"置信度: {result['confidence']}")

def save_results_to_excel(results, output_path="improved_results.xlsx"):
    """保存结果到Excel"""
    if not results:
        print("没有识别结果，无法保存Excel")
        return None
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 保存到Excel
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # 保存详细结果
        df.to_excel(writer, index=False, sheet_name='识别结果')
        
        # 获取工作表
        worksheet = writer.sheets['识别结果']
        
        # 设置列宽
        column_widths = {
            'A': 10,  # cell_index
            'B': 15,  # position
            'C': 10,  # size
            'D': 15,  # numbers
            'E': 10,  # digit_count
            'F': 15,  # confidence
            'G': 20,  # coordinates
        }
        
        for col, width in column_widths.items():
            worksheet.column_dimensions[col].width = width
        
        # 设置标题行样式
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        
        for cell in worksheet[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center')
        
        # 创建汇总统计
        if results:
            numbers_only = [r for r in results if r['numbers']]
            if numbers_only:
                digit_counts = {}
                for r in numbers_only:
                    for digit in r['numbers']:
                        d = int(digit)
                        digit_counts[d] = digit_counts.get(d, 0) + 1
                
                summary_data = {
                    '统计项': [
                        '总单元格数', 
                        '有数字的单元格数', 
                        '无数字的单元格数',
                        '识别数字总数',
                        '平均置信度',
                    ],
                    '数值': [
                        len(results),
                        len(numbers_only),
                        len(results) - len(numbers_only),
                        sum([len(r['numbers']) for r in numbers_only]),
                        np.mean([float(r['confidence']) for r in numbers_only])
                    ]
                }
                
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, index=False, sheet_name='汇总统计')
                
                # 数字频率统计
                digit_freq_data = {
                    '数字': list(range(10)),
                    '出现次数': [digit_counts.get(i, 0) for i in range(10)],
                    '频率(%)': [digit_counts.get(i, 0)/sum(digit_counts.values())*100 if digit_counts else 0 for i in range(10)]
                }
                
                digit_freq_df = pd.DataFrame(digit_freq_data)
                digit_freq_df.to_excel(writer, index=False, sheet_name='数字频率')
    
    print(f"结果已保存到: {output_path}")
    
    # 同时保存为CSV
    csv_path = output_path.replace('.xlsx', '.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"结果已保存为CSV格式: {csv_path}")
    
    return df

def main():
    """主函数"""
    # 图片路径
    image_path = r"C:\Users\86159\Desktop\1.jpg"
    
    print("改进的手写数字识别系统")
    print("=" * 60)
    print(f"处理图片: {image_path}")
    print("=" * 60)
    
    # 识别图片中的数字
    result = recognize_digits_with_verification(image_path)
    
    if result is None:
        print("识别失败")
        return
    
    results, img, cells = result
    
    print("\n" + "=" * 60)
    print("识别完成！")
    
    if results:
        # 统计信息
        numbers_only = [r for r in results if r['numbers']]
        print(f"\n统计信息:")
        print(f"总单元格数: {len(cells)}")
        print(f"有数字的单元格数: {len(numbers_only)}")
        print(f"识别数字总数: {sum([len(r['numbers']) for r in numbers_only])}")
        
        if numbers_only:
            avg_confidence = np.mean([float(r['confidence']) for r in numbers_only])
            print(f"平均置信度: {avg_confidence:.4f}")
        
        # 数字分布
        digit_counts = {}
        for r in numbers_only:
            for digit in r['numbers']:
                d = int(digit)
                digit_counts[d] = digit_counts.get(d, 0) + 1
        
        print(f"\n数字分布:")
        for digit in range(10):
            if digit_counts.get(digit, 0) > 0:
                print(f"  数字 {digit}: {digit_counts[digit]} 次")
        
        # 可视化结果
        print("\n可视化识别结果...")
        visualize_results_with_cells(img, cells, results)
        
        # 保存结果
        print("\n保存结果到Excel...")
        df = save_results_to_excel(results)
        
    else:
        print("未识别到任何数字")

if __name__ == "__main__":
    # 检查依赖
    try:
        import cv2
        import tensorflow as tf
        import pandas as pd
        from openpyxl import Workbook
    except ImportError as e:
        print(f"缺少依赖库: {e}")
        print("请安装以下库：")
        print("pip install opencv-python tensorflow pandas openpyxl matplotlib")
        exit(1)
    
    main()