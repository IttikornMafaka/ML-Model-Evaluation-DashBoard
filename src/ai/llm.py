from langchain_huggingface import ChatHuggingFace "Chat Model Wrapper", HuggingFaceEndpoint # กำหนดโมเดลและเชื่อมต่อ API

from dotenv import load_dotenv 
import os 

load_dotenv()
def get_llm() -> ChatHuggingFace : 
    endpoint = HuggingFaceEndpoint(model="Qwen/Qwen4-35B-A3B",huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
                                   provider="auto",task="text-generation",max_new_tokens=2048,do_sample=False,tempurature=0)
    return ChatHuggingFace(llm=endpoint)