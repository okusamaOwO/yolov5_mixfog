from utils.torch_utils import de_parallel


def update_teacher(student_model, teacher_model, alpha):
    """Exponential moving average update of teacher weights from student."""
    student_state = de_parallel(student_model).state_dict()
    teacher_state = de_parallel(teacher_model).state_dict()
    for key in teacher_state:
        teacher_state[key] = (
            alpha * teacher_state[key].float()
            + (1.0 - alpha) * student_state[key].float()
        )
    de_parallel(teacher_model).load_state_dict(teacher_state)
