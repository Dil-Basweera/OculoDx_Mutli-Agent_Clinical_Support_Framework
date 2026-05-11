import sys
from unittest.mock import MagicMock, patch
import main

class MockResponse:
    def __init__(self, content):
        self.content = content

print("--- Mocking LLM ---")
def run_verification():
    initial_state = {
        "image_path": "test.jpg",
        "clinical_notes": "Patient reports blurred vision in right eye."
    }
    config = {"configurable": {"thread_id": "test_1"}}

    print("\n--- Starting Pipeline Verification ---")
    for event in main.graph.stream(initial_state, config, stream_mode="values"):
        pass 

    print("\n--- Checking Pipeline Interruption ---")
    current_state = main.graph.get_state(config)
    draft = current_state.values.get("report_draft", "")
    print(f"Draft generated before interrupt:\n{draft}")

    print("\n--- Simulating Feedback and Resuming ---")
    main.graph.update_state(config, {"clinician_feedback": "Approved via Mock test."})

    for event in main.graph.stream(None, config, stream_mode="values"):
        pass

    final_state = main.graph.get_state(config)
    final_report = final_state.values.get("final_report", "")
    print(f"\nFinal Report after resume:\n{final_report}")
    print("\n--- Verification Complete ---")

with patch.object(main.ChatOllama, 'invoke', return_value=MockResponse("Mocked Specialist/Draft Analysis Data.")):
    run_verification()
