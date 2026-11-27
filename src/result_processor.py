class ResultProcessor:
    @staticmethod
    def process(detections):
        """
        Xử lý kết quả nhận diện từ danh sách detections của Detector.
        
        Args:
            detections (list): Danh sách các đối tượng nhận diện được.
                               Mỗi đối tượng là 1 dict: {"class_name": ..., "confidence": ..., "box": ...}
                               
        Returns:
            dict: Kết quả đã được tổng hợp, đếm số lượng và gom nhóm.
        """
        total_objects = len(detections)
        counts = {}
        
        # Gom nhóm và đếm
        for det in detections:
            c_name = det['class_name']
            if c_name not in counts:
                counts[c_name] = 0
            counts[c_name] += 1
            
        # Sắp xếp detections theo độ tin cậy giảm dần để hiển thị đẹp hơn
        sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        return {
            "total_objects": total_objects,
            "counts": counts,
            "detections": sorted_detections
        }
    
    @staticmethod
    def format_for_display(processed_result):
        """
        Định dạng kết quả thành chuỗi văn bản dễ đọc để hiển thị lên Giao diện.
        
        Args:
            processed_result (dict): Kết quả trả về từ hàm process()
            
        Returns:
            str: Chuỗi văn bản chứa thống kê dễ đọc.
        """
        if processed_result["total_objects"] == 0:
            return "Không phát hiện đối tượng nào."
            
        lines = []
        lines.append(f"Tổng số đối tượng: {processed_result['total_objects']}")
        lines.append("-" * 20)
        
        for class_name, count in processed_result["counts"].items():
            # Có thể thêm logic dịch tên trái cây tiếng Anh sang tiếng Việt tại đây nếu cần
            lines.append(f"{class_name.capitalize()}: {count}")
            
        return "\n".join(lines)
