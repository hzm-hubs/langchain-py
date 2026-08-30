
def outputInvokeContent(response):
    last_msg = response['messages'][-1]
    if last_msg.type == "ai" and last_msg.content:
        return last_msg.content
    else:
        return "抱歉，我无法处理这个请求"