from modelFactory import ModelSelf

model = ModelSelf()

systemPrompt = """请帮用户解答问题。
#回答要求
不知道的就说不知道，不要随意编造。"""


def main():
    while True:

        prompt = "您好，有什么可以帮您!" if len(model.messages) <= 1 else "\n如有需要可继续提问🙋"

        user_input = input(f"{prompt} \n")

        if user_input.lower() == 'quit':
            print("再见！")
            break

        elif user_input.lower() == 'reset':
            model.reset()
            print("历史记录已重置")
            continue

        elif user_input.lower() == 'history':
            history = model.getHistory()
            for msg in history:
                print(f"{msg.type}: {msg.content}")
            continue

        # 空输入跳过 model.chat
        if not user_input.strip():
            continue
        
        # 调用
        model.stream(user_input)

if __name__ == "__main__":
    main()