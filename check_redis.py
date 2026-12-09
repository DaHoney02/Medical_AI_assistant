import redis

# 连接你的 Redis
r = redis.Redis(
    host='127.0.0.1',
    port=6379,
    db=0,
    decode_responses=True  # 自动转字符串，不用你处理字节
)

print("===== Redis 所有 KEY 列表 =====")
# 列出所有键
keys = r.keys("*")
print(f"总数量：{len(keys)}")
for idx, key in enumerate(keys):
    print(f"{idx+1}. {key}")

print("\n===== 逐个查看内容（自动识别类型） =====")
for key in keys:
    print(f"\n【键】{key}")
    try:
        # 自动判断类型并读取
        type_ = r.type(key)
        if type_ == "string":
            val = r.get(key)
            print(f"类型：string\n内容：{val}")
        elif type_ == "hash":
            val = r.hgetall(key)
            print(f"类型：hash\n内容：{val}")
        elif type_ == "list":
            val = r.lrange(key, 0, -1)
            print(f"类型：list\n内容：{val}")
        elif type_ == "set":
            val = r.smembers(key)
            print(f"类型：set\n内容：{val}")
        else:
            print(f"不支持的类型：{type_}")
    except Exception as e:
        print(f"读取失败：{e}")