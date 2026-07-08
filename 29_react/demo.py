# 模拟 ReAct 循环流执行
class MockWeatherEnv:
    def execute(self, action_query):
        if "北京" in action_query:
            return "北京今日气温 26摄氏度，多云。"
        return "未找到相关城市气温。"

def run_agent_step(query, step=1):
    env = MockWeatherEnv()
    
    if step == 1:
        print(f"Query: {query}")
        # 模拟模型输出 Thought & Action
        thought = "我不知道今天的天气，我需要查询北京的气温。"
        action = "Search[北京天气]"
        print(f"Model Thought: {thought}")
        print(f"Model Action:  {action}")
        return action
        
    if step == 2:
        observation = env.execute("北京天气")
        print(f"Environment Observation: {observation}")
        # 模型继续生成最终答案
        thought_2 = "已拿到实时温度为26度。"
        final_answer = f"北京现在的天气温度是 26度。"
        print(f"Model Final Answer: {final_answer}")

# 运行两步 ReAct
action = run_agent_step("北京现在的气温多少度？", step=1)
print("-" * 40)
run_agent_step("北京现在的气温多少度？", step=2)
