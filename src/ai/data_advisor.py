from langchain_core.output_parsers import PydanticOutputParser
from src.ai.llm import get_llm
from src.ai.prompts import get_data_advisor_prompt

from src.schemas.suggestion import SuggestionReport
from src.schemas.inspection import InspectionReport

# Output Parser Report 

'''
Parser มีหน้าที่ทั้งก่อนและหลังเรียก LLM
- ก่อน: บอก LLM ว่าต้องตอบรูปแบบไหน
- หลัง: ตรวจสอบว่า LLM ตอบตรงตาม Schema หรือไม่
'''

def get_data_advisor_chain() : 
    # Create Outpur Parser
    # กำหนดว่าคำตอบต้องตรงกับ SuggestionReport Schema
    parser = PydanticOutputParser(pydantic_object=SuggestionReport)
    
    # Prompt 
    prompt = get_data_advisor_prompt()
    
        # Add format Instruction ： คำสั่งที่บอก LLM ว่า ต้องตอบกลับมาในรูปแบบใด นำคำสั่งจาก Schema ไปแทนที่ Placeholder ใน Prompt
        # เป็นการนำ Format Instructions ที่สร้างจาก Schema มาแทนที่ตัวแปร {format_instructions} ภายใน Prompt ล่วงหน้า
    prompt= prompt.partial(format_instructions=parser.get_format_instructions())
    
    # llm
    llm = get_llm()
    
    # Chain
    chain = prompt | llm | parser
    return chain   

# รับผลการตรวจสอบ Dataset ส่งให้ LLM วิเคราะห์ และคืนคำแนะนำในรูปแบบ SuggestionReport
def generate_suggestions(report: InspectionReport) -> SuggestionReport:

    chain = get_data_advisor_chain()

    result = chain.invoke({"inspection_report": report.model_dump_json(indent=2)})

    return result