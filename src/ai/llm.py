from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint # กำหนดโมเดลและเชื่อมต่อ API Chat Model wrapper
# https://reference.langchain.com/python/langchain-huggingface/llms/huggingface_endpoint/HuggingFaceEndpoint
from dotenv import load_dotenv 
import os 

load_dotenv()
def get_llm() -> ChatHuggingFace : 
    endpoint = HuggingFaceEndpoint(model="Qwen/Qwen4-35B-A3B",huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
                                   provider="auto",task="text-generation",max_new_tokens=2048,do_sample=False)
    return ChatHuggingFace(llm=endpoint)