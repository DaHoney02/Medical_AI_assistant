from mysql_db import mysql
print(mysql.get_all_kb())


import fitz  # 导入模块

# 1. 打开一个现有文档
doc = fitz.open("2020-03-17__厦门灿坤实业股份有限公司__200512__闽灿坤__2019年__年度报告.pdf")
print(f"文档名: {doc.metadata.get('title', 'N/A')}") # 读取元数据

# # 2. 获取第一页
page = doc[4]
# print(doc)
#
# 3. 提取第一页的所有文本
text = page.get_text()
print("第一页文本:", text[:100]) # 打印文本的前100个字符
for table in page.find_tables():  # 直接遍历page.find_tables()返回的表格列表
    df = table.to_pandas()

    print(df)
#
#
#
for page in doc:
    page_num = page.number               # 0-based
    image_list = page.get_images()
    for img_idx, img in enumerate(image_list, start=1):
        xref = img[0]
        pix = fitz.Pixmap(doc, xref)
        # （可选的颜色转换）
        if pix.n - pix.alpha > 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save(f"page{page_num+1}_img{img_idx}.png")   # 页码+1 让文件名从 1 开始
        pix = None
        print(f"图片保存成功：page{page_num+1}_img{img_idx}.png")
# ---------- 编辑示例 ----------
# 4. 在页面上添加一段文字
# new_rect = fitz.Rect(100, 100, 300, 150)  # 定义一个文字框的位置
# page.insert_textbox(new_rect, "这段文字由 fitz 添加！", fontsize=12)
#
# # 5. 保存修改后的文档为一个新文件，并回收资源
# doc.save("modified_example.pdf")
# doc.close()
#
